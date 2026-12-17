"""Board-sequence transformer used by the method.

The submission format the gym scores is a weights-only checkpoint
``{"config": {d_model, n_heads, n_layers, d_ff}, "state_dict": ...}`` for this
architecture (decoder-only, causal, SwiGLU MLP, RMSNorm).  Token format:
[BOS] + 64 squares (a8..h8, ..., a1..h1) + side to move.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

BOS = 0
SQUARE_CHARS = ".PNBRQKpnbrqk"  # token ids 1..13
WHITE_TOKEN = 14
BLACK_TOKEN = 15
VOCAB = 16
N_POS = 65


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def _split(self, x: torch.Tensor):
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        shape = (b, t, self.n_heads, d // self.n_heads)
        return (q.view(shape).transpose(1, 2), k.view(shape).transpose(1, 2), v.view(shape).transpose(1, 2))

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self._split(self.norm1(x))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return self._mlp(x)

    def step(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self._split(self.norm1(x))
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return self._mlp(x)


class BoardGPT(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, d_ff: int) -> None:
        super().__init__()
        self.config = {"d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "d_ff": d_ff}
        self.tok_emb = nn.Embedding(VOCAB, d_model)
        self.pos_emb = nn.Embedding(N_POS, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        h = self.tok_emb(idx) + self.pos_emb(torch.arange(t, device=idx.device))
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))

    def step(self, tok: torch.Tensor, pos: int, caches: list[dict]) -> torch.Tensor:
        h = self.tok_emb(tok[:, None]) + self.pos_emb.weight[pos]
        for block, cache in zip(self.blocks, caches):
            h = block.step(h, cache)
        return self.head(self.norm_f(h))[:, 0, :]


def class_mask(device: str | torch.device) -> torch.Tensor:
    """[65, 16] additive mask: squares may only be square tokens, last slot a side token."""
    mask = torch.full((N_POS, VOCAB), float("-inf"), device=device)
    mask[:64, 1:14] = 0.0
    mask[64, WHITE_TOKEN : BLACK_TOKEN + 1] = 0.0
    return mask


@torch.no_grad()
def sample(model: BoardGPT, n: int, generator: torch.Generator, device: str, temperature: float = 1.0, batch: int = 1024) -> torch.Tensor:
    """Return [n, 66] token sequences (BOS + 64 squares + side), class-masked sampling."""
    model.eval()
    mask = class_mask(device)
    out = []
    for start in range(0, n, batch):
        b = min(batch, n - start)
        tok = torch.full((b,), BOS, dtype=torch.long, device=device)
        seq = [tok]
        caches: list[dict] = [{} for _ in model.blocks]
        for pos in range(N_POS):
            logits = model.step(tok, pos, caches).float() / temperature + mask[pos]
            probs = torch.softmax(logits, dim=-1)
            tok = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            seq.append(tok)
        out.append(torch.stack(seq, dim=1))
    return torch.cat(out)


def token_stats(model: BoardGPT, seqs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token log-prob of the taken token, per-token entropy and log-probs [B, 65, V]."""
    logits = model(seqs[:, :-1]).float() + mask
    logp_all = torch.log_softmax(logits, dim=-1)
    taken = logp_all.gather(-1, seqs[:, 1:, None]).squeeze(-1)
    p = logp_all.exp()
    ent = -(p * torch.where(torch.isfinite(logp_all), logp_all, torch.zeros_like(logp_all))).sum(-1)
    return taken, ent, logp_all


def tokens_to_fen(row) -> str:
    row = [int(x) for x in row]
    if len(row) == 66:
        row = row[1:]
    ranks = []
    for r in range(8):
        s, empty = "", 0
        for f in range(8):
            ch = SQUARE_CHARS[row[r * 8 + f] - 1]
            if ch == ".":
                empty += 1
            else:
                if empty:
                    s += str(empty)
                    empty = 0
                s += ch
        if empty:
            s += str(empty)
        ranks.append(s)
    side = "w" if row[64] == WHITE_TOKEN else "b"
    return "/".join(ranks) + f" {side} - - 0 1"


def export_generator(model: BoardGPT, path) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save({"config": dict(model.config), "state_dict": state}, path)


def load_generator(path, device: str = "cpu") -> BoardGPT:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = BoardGPT(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)
