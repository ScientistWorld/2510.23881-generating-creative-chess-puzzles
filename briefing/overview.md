# Overview

Paper 2510.23881 studies automated generation of creative chess puzzles. It
defines machine-checkable puzzle quality: legality, a unique solution,
counter-intuitiveness under shallow versus deep engine search, novelty with
respect to Lichess, and diversity. It trains generative models of chess
positions on Lichess puzzles.

Its main result is that RL from engine feedback, with diversity filtering,
raises an autoregressive transformer's rate of unique counter-intuitive
puzzles from 0.22% (supervised only) to 2.5%. The generated positions stay
novel and diverse.

In this gym a submission is a generator. The evaluator samples it, checks
the samples with a fixed Stockfish protocol, and reports the share of
samples that are novel qualified puzzles, together with legality and
diversity. The gym runs at a reduced scale; `scoring/reference.json` keeps
the paper's reported numbers under `_paper_reported`.
