# Overview

This paper studies automated generation of creative chess puzzles. It defines machine-checkable puzzle quality metrics for legality, unique solution, novelty, diversity, and counter-intuitiveness, then trains FEN-sequence generative models on Lichess puzzles.

The main method starts with an autoregressive transformer and improves it using critic-free PPO with engine-based rewards. The paper reports that RL raises the rate of unique counter-intuitive puzzles from 0.22% for the supervised transformer to about 2.5%, while keeping generated positions diverse enough to avoid collapse.
