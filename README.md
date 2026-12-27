# Random Spiking Feature Maps

**Zihan Dai and Huanfei Ma** · School of Mathematical Sciences, Soochow University

[中文复现指南](README_zh.md) · [Training and data](REPRODUCING.md) · [Figure and table index](PAPER_MAP.md) · [Main results](benchmarks/output/overview.csv)

Code and experiment records for *Random Spiking Feature Maps: Finite-Sample Representation and Efficient Readout Learning*. RSFM samples filtered spikes from a fixed population of random LIF neurons. An affine readout is fitted by ridge regression. The matched surrogate-gradient SNN jointly trains the input weights and the readout.

## Reproduce the results offline

Use Python 3.12 in a fresh environment. From the repository root, run

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python plot_results.py
~~~

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Once dependencies are installed, both commands run without network access, PyTorch or a GPU. Run Python with assertions enabled. A clean run ends with `All offline checks passed` and writes derived tables to `generated/`. The plotting command checks the data again and builds Figures 2–19 under `generated/figures/`. The plots reproduce the data with small layout differences from the typeset panels. Figure 1 is a conceptual diagram.

## Main benchmarks

Each method uses the same input sequences, initial hidden parameters and sampling times within each pair. Test accuracies are means over seeds 11, 22 and 33. Times are mean seconds for one RSFM fit and eight SG-SNN epochs, excluding validation and testing.

| Task | RSFM (%) | SG-SNN (%) | RSFM (s) | SG-SNN (s) | SG / RSFM | Paired targets reached by SG |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 95.13 | 96.25 | 10.071 | 154.084 | 15.30 | 3/3 |
| N-MNIST | 94.35 | 93.95 | 6.822 | 74.351 | 10.90 | 2/3 |
| DVS Gesture | 63.76 | 64.27 | 0.762 | 10.619 | 13.93 | 2/3 |
| POKER-DVS | 100.00 | 80.00 | 0.048 | 1.296 | 27.00 | 3/3 |

- **Model selection.** Test SG-SNN at the earliest epoch with maximum validation accuracy. On POKER-DVS, validation has eight clips and testing has 20. All three epoch-8 models scored 100% on the test set.
- **Time to target.** Use the RSFM validation count for each task and seed. Include every validation pass. In 10 of 12 pairs SG-SNN reached this target within eight epochs. RSFM was earlier in all ten. Two runs remained below target. See [individual pairs](benchmarks/output/matches.csv).
- **Timing scope.** MNIST used an RTX 4060 Ti with online encoding. Event tasks used four CPU threads with pre-binned inputs. Compare times within each task. The supplementary CPU sweep uses different sizes and exhibits both speed orderings.

## Train from scratch

The three synthetic tasks require no external dataset. Run one or all in the same environment.

~~~bash
python -m pip install -r requirements-toys.txt
python run_toys.py all
~~~

Use `static`, `sync` or `order` for a single task. Each run executes the original notebook cells, creates a new folder under `generated/toy_v3_runs/` and checks the test scores against the archive. The notebook sources are also editable in JupyterLab.

The [training guide](REPRODUCING.md) covers the four benchmarks, theory sweep, fixed-dimension study and four full-split CPU configurations. Original third-party datasets and trained model weights are excluded. Archived timing and aggregate metrics support offline checks. Main MNIST has no archived per-image test predictions. A fresh run can differ across hardware, random number generators, numerical libraries and thread schedules.

## Repository guide

| Directory | Contents |
|---|---|
| [theory](theory/) | 30 widths, 32 trials each, encoding checks, rank, residual and Gram records |
| [benchmarks](benchmarks/) | MNIST and three event benchmarks, split IDs, logs and event predictions |
| [ablation](ablation/) | MNIST at fixed feature dimension 5,120, 39 distinct fits, 24 spectra |
| [toys](toys/) | Static XOR, synchrony and order XOR, including reset controls |
| [extended](extended/) | Full-split MNIST CPU records and notebooks for Supplement S6 |
| [plots](plots/) | Auxiliary plotting scripts called by the root plotting command |

Some original records use the internal identifier `RanSNN` for the fixed random feature model evaluated here. The accompanying configurations specify the actual sampling and readout. These identifiers are retained for traceability. See [CITATION.cff](CITATION.cff) for software attribution.
