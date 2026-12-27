# Training and data

Use a clean working copy. The offline checks in [README.md](README.md) require only the tracked result records. Fresh training requires the corresponding input data, environment and sufficient memory. Choose a separate Python 3.12 environment for each of the GPU, CPU and analysis workflows. Commands below start in the repository root unless stated otherwise. Run notebooks from their own directory, restart the kernel and execute cells in order.

## Theory sweep

Install the packages in `requirements-toys.txt` and JupyterLab. Run `python theory/prepare_panel.py` to fetch the Keras copy of MNIST, check the file digest and verify the fixed indices. Alternatively use `--mnist PATH` with an existing Keras mnist.npz. For uncompressed MNIST IDX files, run `python rebuild_panel.py PATH_TO_RAW` inside theory instead.

Run [the width notebook](theory/RanSNN_30widths.ipynb). It creates a new time-stamped result directory. The archived sweep covers 30 widths and 32 draws per width. A fixed encoding of 1,000 examples uses 20 steps and samples 1, 7, 14 and 20. Widths within a draw share neuron prefixes. The two wide reference Grams have 16,384 neurons each. Numerical rank, training residuals and Gram deviations describe the training sample.

## MNIST benchmark

Install `benchmarks/mnist/requirements.txt` using pip. Select the PyTorch build for your hardware. The historical run used Python 3.9.25, PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.6 on an RTX 4060 Ti. The requirements file targets a current Python environment with the same model-library versions.

Run [04_MNIST_Nov12.ipynb](benchmarks/mnist/04_MNIST_Nov12.ipynb). This notebook was reconstructed from the configurable implementation and archived configuration. The default full_val preset plus OVERRIDES yields 10,000/3,000/2,000 examples, M=5,000, L=200, K=20 and 100,000 features. To test the workflow, set MODE to "smoke" and OVERRIDES to {} together. The notebook downloads MNIST via torchvision, writes a fresh mnist_benchmark_runs directory and includes an additional ELM control. Only the two spiking models enter the main comparison. Allow extra memory for the full fit. The historical full run used about 5 GiB of GPU memory at peak for RSFM.

## Event benchmarks

Install `benchmarks/events/requirements.txt` in a CPU environment. PyTorch 2.7.1, NumPy 2.3.5 and four threads were used for the archived runs. From the root, try the smallest dataset first.

~~~bash
cd benchmarks/events
python download.py POKER
python prepare.py data POKER
python benchmark.py POKER
~~~

Replace POKER with NMNIST or Gesture. For all three, run the three scripts without arguments. The download script checks the archived release digests. Local copies can be placed in the data directory using the filenames below. Allow about 4.3 GB for the archives and at least 7 GB of available disk. Three-seed training time is hardware dependent. New results go under runs in a new timestamped folder. After preparing all three datasets, run `python benchmarks/check_profiles.py` from the repository root.

| Task and source | Files to obtain | Preparation and split |
|---|---|---|
| [N-MNIST](https://doi.org/10.3389/fnins.2015.00437), [archive](https://www.kaggle.com/datasets/khoahongg/n-mnist) | kag.zip | 2×2 pooling, 10 ms bins, 10,000/3,000/2,000 |
| [DVS Gesture](https://doi.org/10.1109/CVPR.2017.781), Tonic conversion | ibmGestureTrain.tar.gz and ibmGestureTest.tar.gz | 4×4 pooling, 50 ms bins, subjects 1–20/21–23/24–29 |
| [POKER-DVS](https://doi.org/10.3389/fnins.2015.00481), Tonic conversion | pips_train.tar.gz and pips_test.tar.gz | 30 relative bins, 40/8/20 clips |

Use the dataset providers' terms. [download.py](benchmarks/events/download.py) specifies exact mirrors and checksums. Network access and availability may vary. Keep the original cache CSV manifests for comparison. The event notebook can run from archived predictions alone with RETRAIN left False.

## Fixed feature dimension

The [ablation notebook](ablation/MNIST_MK5120.ipynb) can display archived results or launch an independent run. For a command-line run on Linux or WSL, use GCC with OpenMP, approximately 6 GB free RAM and 7 GB disk space. Install `ablation/requirements.txt`. Use an empty work directory because the scripts resume existing fits. In a Bash shell run

~~~bash
mkdir -p generated
work=$(mktemp -d generated/mk5120.XXXXXX)
cp ablation/*.py ablation/lif.c ablation/split_ids.npz "$work/"
cd "$work"
set -e
for stage in data_prep check run spectrum interval summarize diagnose verify_first figures
do
    python "$stage.py"
done
~~~

Data preparation checks the Keras MNIST file before encoding. The C implementation uses six threads by default. The check stage compares the optimized forward pass with NumPy. The 42 schedule rows correspond to 39 fits because both schedules coincide at M=64. Spectrum and timing comparisons use 24 fits. The main MNIST GPU run uses a different random stream.

## Toy experiments

See [run_toys.py](run_toys.py). The archived task names are static, sync and order. For each condition, 400 training, 400 validation and 2,000 test examples were generated independently for each of three repeats. The synchrony experiment uses six negative-pair coincidence levels. Order-XOR controls use the fixed scale and refit each readout. The CLI checks all test scores, using absolute tolerance 1e-9. When a score differs, keep the fresh run and compare per-example margins and validation choices.

## Full MNIST CPU comparison

Install `extended/requirements.txt` separately. Use the CPU build or set the device override to cpu. Use four CPU threads. Each configuration uses 55,000/5,000/10,000 images, five SG epochs and batch size 128.

| Notebook | MODE | M, L, K |
|---|---|---|
| [Shared notebook](extended/RSFM_MNIST.ipynb) | full | 128, 12, 4 |
| Same notebook, fresh kernel | wide | 1024, 12, 4 |
| [M2000](extended/M2000/RSFM_MNIST_M2000_T30_K8.ipynb) | large | 2000, 30, 8 |
| [M3000](extended/M3000/RSFM_MNIST_M3000_K10.ipynb) | large | 3000, 12, 10 |

Use `python extended/compare_validation.py` to recompute the archived ratios. Compare any fresh run to the reference checkpoints in the matching M folder. The printed means of SG/RSFM time to the paired target round to 1.31, 0.90, 1.27 and 0.59.

For a new training run, use `python extended/compare_validation.py PATH_TO_NEW_RUN` with a directory containing config.json and checkpoints.csv. The script accepts multiple folders and saves generated/fresh_pairs.csv. Some historical notebooks additionally explore times to a test score. Supplement S6 uses only the paired validation counts and the cumulative training-plus-validation clock.
