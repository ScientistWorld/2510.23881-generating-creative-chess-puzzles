# Generating Creative Chess Puzzles

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.23881"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.23881-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.23881](https://arxiv.org/abs/2510.23881) |
|:---|:---|

## Summary

This paper studies automated generation of creative chess puzzles. It defines machine-checkable puzzle quality metrics for legality, unique solution, novelty, diversity, and counter-intuitiveness, then trains FEN-sequence generative models on Lichess puzzles.

## Problem

Can an automated system generate legal chess positions that function as high-quality puzzles: a single best move is clearly better than alternatives, the winning idea is difficult to find by shallow search, and generated positions are novel and diverse rather than near-duplicates?

## The paper's method

The paper trains discrete generative models for FEN chess positions and then improves an autoregressive transformer with reinforcement learning from machine feedback. The feedback rewards positions that pass engine-based uniqueness and counter-intuitiveness checks while preserving realism and diversity.

## Run it

```bash
pip install sciworld
sw research 2510.23881 --mode innovate --agent claude-code
sw evaluate 2510.23881
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

