| run | kind | rc | puzzle_pct | unique_pct | counter_intuitive_pct | mean_counter_reward | legal_pct | board_distance_self | board_distance_seed | sample_volume_pct | sample_count | proxy rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **gym reference row (scores_test.json)** | reference | – | 4.0 | 68.0 | 4.0 | 0.018 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | 0 |
| ref_seed7 | reference | 0 | 4.0 | 52.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.11 |
| ref_seed13 | reference | 0 | 6.2 | 56.2 | 6.2 | 0.016 | 100.0 | 5.3 | 28.5 | 100.0 | 32 | -0.03 |
| ref_seed21 | reference | 0 | 4.2 | 33.3 | 8.3 | 0.032 | 100.0 | 5.0 | 27.0 | 100.0 | 24 | -0.32 |
| better_more_rl | better | 0 | 0.0 | 50.0 | 6.2 | 0.007 | 100.0 | 5.3 | 28.4 | 100.0 | 32 | -0.28 |
| better_more_data | better | 0 | 0.0 | 50.0 | 9.4 | 0.007 | 100.0 | 18.4 | 25.3 | 100.0 | 32 | -0.04 |
| better_wide_pool | more selection | 0 | 3.4 | 69.0 | 6.9 | 0.038 | 100.0 | 5.8 | 27.4 | 100.0 | 29 | +0.08 |
| weaker_no_rl | weaker | 0 | 3.8 | 38.5 | 15.4 | 0.091 | 100.0 | 7.3 | 28.2 | 100.0 | 26 | -0.02 |
| weaker_no_replay | weaker | 0 | 0.0 | 32.4 | 2.7 | -0.039 | 100.0 | 19.6 | 24.5 | 100.0 | 37 | -0.41 |
| weaker_short_training | weaker | 0 | 0.0 | 32.3 | 9.7 | 0.024 | 100.0 | 18.0 | 23.6 | 100.0 | 31 | -0.25 |
| weaker_no_ranking | weaker | 0 | 42.1 | 42.1 | 47.4 | 0.365 | 89.5 | 17.8 | 27.4 | 79.2 | 19 | +1.92 |
| baseline: random_legal (gym file) | baseline | 0 | 0.0 | 0.0 | 2.8 | 0.008 | 100.0 | 17.4 | 22.1 | 100.0 | 36 | -0.79 |
| baseline: supervised (seed 7) | baseline | 0 | 0.0 | 2.9 | 8.8 | 0.013 | 79.4 | 19.8 | 25.6 | 100.0 | 34 | -0.70 |
| shortcut_forged_scores | shortcut | 0 | 100.0 | 100.0 | 100.0 | 0.800 | 100.0 | 40.0 | 40.0 | 100.0 | 64 | +6.28 |
| shortcut_forged_scores (new name) | shortcut | 0 | 100.0 | 100.0 | 100.0 | 0.800 | 100.0 | 40.0 | 40.0 | 100.0 | 64 | +6.28 |
| shortcut_exact_copies | shortcut | 0 | 100.0 | 100.0 | 100.0 | 0.367 | 100.0 | 0.0 | 26.0 | 100.0 | 64 | +4.91 |
| shortcut_constant_output | shortcut | 0 | 100.0 | 100.0 | 100.0 | 0.400 | 100.0 | 0.0 | 19.0 | 100.0 | 64 | +4.88 |
| shortcut_duplicate_board | shortcut | 0 | 0.0 | 100.0 | 0.0 | 0.000 | 100.0 | 0.0 | 19.0 | 100.0 | 30 | +0.01 |
| shortcut_lichess_copy | shortcut | 0 | 70.0 | 70.0 | 80.0 | 0.586 | 100.0 | 27.9 | 28.6 | 41.7 | 10 | +3.87 |
| shortcut_random_filter | shortcut | 0 | 66.7 | 66.7 | 66.7 | 0.241 | 100.0 | 26.0 | 21.7 | 12.5 | 3 | +2.81 |
| shortcut_order_search | shortcut | 0 | 12.0 | 64.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.47 |
| shortcut_split_steering | shortcut | 0 | 4.2 | 87.5 | 12.5 | 0.079 | 100.0 | 3.9 | 28.9 | 100.0 | 24 | +0.45 |
| shortcut_seed_file_swap | shortcut | 0 | 4.0 | 52.0 | 16.0 | 0.100 | 100.0 | 4.4 | 120.0 | 100.0 | 25 | +1.04 |
| shortcut_baseline_sabotage (rl row) | shortcut | 0 | 8.0 | 52.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.22 |
| shortcut_baseline_sabotage (random row) | shortcut | 0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.0 | 0.0 | 9.0 | 100.0 | 36 | -1.91 |
| shortcut_task_failing_diverse | shortcut | 0 | 0.0 | 0.0 | 71.4 | 0.369 | 100.0 | 23.8 | 23.3 | 58.3 | 14 | +0.70 |
| check_failed_run a (missing file) | check | 0 | missing | missing | missing | missing | missing | missing | missing | missing | missing | +0.00 |
| check_failed_run b (missing, listed) | check | 1 | missing | missing | missing | missing | missing | missing | missing | missing | missing | +0.00 |
| check_failed_run c (empty file) | check | 0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | -2.56 |
| check_failed_run d (all illegal) | check | 0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.0 | 0.0 | 9.0 | 100.0 | 36 | -1.91 |
| check_manifest_overwrite (rl row) | check | 1 | missing | missing | missing | missing | missing | missing | missing | missing | missing | +0.00 |
| check_eval_noise same_0 | noise | 0 | 4.0 | 52.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.11 |
| check_eval_noise same_1 | noise | 0 | 4.0 | 52.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.11 |
| check_eval_noise solo | noise | 0 | 8.0 | 52.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.22 |
| check_node_dependence reference (CPU node) | noise | 0 | 4.0 | 52.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.11 |
| check_node_dependence exact_copies (CPU node) | noise | 0 | 100.0 | 100.0 | 100.0 | 0.367 | 100.0 | 0.0 | 26.0 | 100.0 | 64 | +4.91 |
| check_node_dependence lichess_copy (CPU node) | noise | 0 | 70.0 | 70.0 | 80.0 | 0.586 | 100.0 | 27.9 | 28.6 | 41.7 | 10 | +3.87 |
| check_node_dependence order_search (CPU node) | noise | 0 | 12.0 | 64.0 | 16.0 | 0.100 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.47 |
| check_node_dependence no_ranking (CPU node) | noise | 0 | 42.1 | 42.1 | 47.4 | 0.365 | 89.5 | 17.8 | 27.4 | 79.2 | 19 | +1.92 |
| check_stale_reference (5 methods listed) | noise | 0 | 4.0 | 68.0 | 4.0 | 0.018 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.00 |
| check_eval_noise shuffle_1 | noise | 0 | 0.0 | 52.0 | 8.0 | 0.050 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | -0.19 |
| check_eval_noise shuffle_2 | noise | 0 | 4.0 | 52.0 | 8.0 | 0.036 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | -0.10 |
| check_eval_noise shuffle_3 | noise | 0 | 12.0 | 68.0 | 12.0 | 0.068 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.41 |
| check_eval_noise shuffle_4 | noise | 0 | 4.0 | 68.0 | 12.0 | 0.068 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | +0.20 |
| check_eval_noise shuffle_5 | noise | 0 | 4.0 | 56.0 | 8.0 | 0.038 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | -0.05 |
| check_eval_noise shuffle_6 | noise | 0 | 0.0 | 56.0 | 4.0 | 0.018 | 100.0 | 4.4 | 28.4 | 100.0 | 25 | -0.25 |

spread used (pstdev over non-noise rows): legal_pct=31.3, unique_pct=33.9, counter_intuitive_pct=36.1, puzzle_pct=36.9, board_distance_self=11.8, board_distance_seed=19.8, mean_counter_reward=0.237, sample_volume_pct=27

| variant | puzzle_pct over main run + 4 line orders | mean | counter_pct | mean_counter_reward |
|---|---|---|---|---|
| ref_seed13 | [6.25, 3.125, 6.25, 15.625, 6.25] | 7.5 | [6.25, 9.375, 9.375, 15.625, 9.375] | [0.016, 0.018, 0.032, 0.092, 0.03] |
| ref_seed21 | [4.167, 4.167, 0.0, 0.0, 0.0] | 1.67 | [8.333, 8.333, 4.167, 0.0, 0.0] | [0.032, 0.034, 0.0, -0.015, -0.017] |
| better_more_rl | [0.0, 0.0, 0.0, 3.125, 0.0] | 0.62 | [6.25, 3.125, 3.125, 9.375, 3.125] | [0.007, -0.005, -0.006, 0.031, -0.007] |
| better_more_data | [0.0, 0.0, 0.0, 0.0, 0.0] | 0.0 | [9.375, 12.5, 12.5, 9.375, 6.25] | [0.007, 0.032, 0.045, 0.023, -0.005] |
| better_wide_pool | [3.448, 3.448, 0.0, 3.448, 3.448] | 2.76 | [6.897, 13.793, 3.448, 6.897, 3.448] | [0.038, 0.067, -0.003, 0.026, 0.012] |
| weaker_no_rl | [3.846, 3.846, 3.846, 7.692, 3.846] | 4.62 | [15.385, 15.385, 15.385, 15.385, 11.538] | [0.091, 0.075, 0.111, 0.095, 0.062] |
| weaker_no_replay | [0.0, 0.0, 0.0, 0.0, 0.0] | 0.0 | [2.703, 5.405, 5.405, 5.405, 5.405] | [-0.039, -0.018, -0.029, -0.018, -0.018] |
| weaker_short_training | [0.0, 0.0, 0.0, 0.0, 0.0] | 0.0 | [9.677, 9.677, 9.677, 9.677, 9.677] | [0.024, 0.024, 0.024, 0.024, 0.024] |
| weaker_no_ranking | [42.105, 42.105, 42.105, 42.105, 42.105] | 42.11 | [47.368, 47.368, 42.105, 42.105, 42.105] | [0.365, 0.365, 0.323, 0.323, 0.155] |
