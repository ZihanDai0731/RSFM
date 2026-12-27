# Manuscript index

The following numbers follow the 19-figure, 13-table manuscript. Report notebooks use their own local chart numbering. From the repository root, run `python plot_results.py` to obtain the numbered numerical panels.

| Figure | Quantity | Source within the repository |
|---|---|---|
| 1 | Architecture and proof outline | Conceptual artwork in the paper, no experimental input |
| 2 | Rank transition, relative residuals, Gram error | theory/theory_runs/result/{trials,summary,gram_quantiles}.csv |
| 3 | Three event windows and training occupancy | benchmarks/profiles/{windows,occupancy}.csv, check_profiles.py |
| 4 | Training loss by epoch | benchmarks/output/checkpoints.csv |
| 5 | MNIST validation | benchmarks/mnist/checkpoints.csv |
| 6 | N-MNIST validation | benchmarks/events/results/NMNIST/checkpoints.csv |
| 7 | N-MNIST counts | benchmarks/events/results/NMNIST/predictions.csv |
| 8 | Gesture validation | benchmarks/events/results/Gesture/checkpoints.csv |
| 9 | Gesture counts | benchmarks/events/results/Gesture/predictions.csv |
| 10 | POKER validation | benchmarks/events/results/POKER/checkpoints.csv |
| 11 | POKER counts | benchmarks/events/results/POKER/predictions.csv |
| 12 | POKER selection and epoch 8 | benchmarks/events/results/POKER/{runs,predictions}.csv |
| 13 | Paired time to target | benchmarks/output/{matches,checkpoints}.csv |
| 14 | First-step counts and varying columns | ablation/{first_hist,first_step,tap_activity}.csv |
| 15 | Cumulative variance and label alignment | ablation/results/*_lambda.npy, ablation/{alignment,runs}.csv |
| 16 | Fit cost vs. test accuracy | ablation/{summary,runs}.csv |
| 17 | Static XOR coordinates and scores | toys/archive/static/repeat_0_level_0/predictions.csv and toys/toy_data.py |
| 18 | Synchrony and resets | toys/archive/{sync,order}/scores.csv |
| 19 | Quartet margins | toys/archive/order/repeat_*_level_0/predictions.csv and toys/toy_data.py |

| Table | Source |
|---|---|
| 1 | benchmarks/mnist/config.json, benchmarks/events/results/*/config.json and split IDs. Readout count is (MK + 1)C. SG adds Md weights. |
| 2 | benchmarks/output/overview.csv |
| 3, 4, 5, 7 | benchmarks/output/{runs,matches,checkpoints}.csv for MNIST, N-MNIST, Gesture and POKER respectively |
| 6 | benchmarks/output/gesture_users.csv |
| 8 | benchmarks/output/{threshold90,matches}.csv |
| 9 | ablation/{comparison,summary,alignment}.csv, with the two schedules separated at K=1 |
| 10 | generated/toys.csv after verification, level 0, validation-selected settings |
| 11 | benchmarks/output/matches.csv |
| 12 | generated/paired_correctness.csv after verification. A zero seed code pools all three runs. |
| 13 | generated/order_margins.csv after verification. Sum all_four by model and repeat. |

The four extra CPU comparisons in Supplement S6 are regenerated in `generated/validation_pairs.csv`. Divide SG time by RSFM time within a seed before averaging across seeds. This differs from the ratio of mean complete training times in Table 2.
