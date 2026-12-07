FAMamba: Frequency-Aware Mamba
Reference implementation for "Frequency-Aware Mamba: A State-Space Model with Seasonal Decomposition for Long-Horizon Time-Series Forecasting."

Selective state-space models (Mamba/S6) use a real diagonal state matrix. A real pole produces a purely decaying exponential kernel, so the layer is a one-pole low-pass filter whose cutoff is governed by the same step size Δ that sets its memory length. Long memory therefore forces seasonal attenuation. FAMamba replaces those real poles with band-matched complex poles and a frequency-decoupled discretization in which Δ controls decay only, so long memory and seasonal bandwidth stop competing.

Why there is no mamba-ssm dependency
The selective scan is implemented from scratch in pure PyTorch as a log-depth Blelloch associative scan (src/layers/scan.py). There is no custom CUDA kernel, no Triton, and no causal-conv1d. Every result in the paper is reproducible on a CPU-only machine, just more slowly.

Install
git clone https://github.com/sadia-inamulhaq/Frequency-Aware-Mamba.git
cd famamba
pip install -r requirements.txt
python -m src.data.download --all        # ~350 MB into ./dataset
Reproduce
# One cell of the main table
python -m scripts.run_main --dataset etth1 --model famamba --pred_len 96 --seed 2021

# The full main benchmark (6 models x 4 datasets x 4 horizons)
python -m scripts.run_main --all

# Ablations, efficiency, significance tests
python -m scripts.run_ablation --all
python -m scripts.run_efficiency
python -m analysis.stats_tests

# Every figure and table in the paper, from results/runs/*.json
python -m analysis.make_figures
python -m analysis.make_tables
Append --smoke to any command for a 2-epoch, subsampled CPU run that finishes in under a minute and exercises the same code path.

Layout
configs/      base.yaml + datasets/*.yaml + models/*.yaml, deep-merged at load
src/data/     download, TSLib-compatible windowing and splits, periodogram tools
src/layers/   scan.py, brs6.py (the contribution), lsd.py, revin.py
src/models/   famamba.py and baselines/
src/          losses.py, metrics.py (MSE/MAE/PBSE), train.py, eval.py
scripts/      run_main.py, run_ablation.py, run_efficiency.py
analysis/     make_figures.py, make_tables.py, stats_tests.py
results/runs/ one JSON per run, committed
paper/        manuscript, generated figures and tables
Data
All four datasets are the standard preprocessed CSVs mirrored at thuml/Time-Series-Library (CC BY 4.0):

Dataset	Variables	Sampling	Split	Original source
ETTh1	7	1 hour	6:2:2	https://github.com/zhouhaoyi/ETDataset
ETTm1	7	15 min	6:2:2	https://github.com/zhouhaoyi/ETDataset
Weather	21	10 min	7:1:2	https://www.bgc-jena.mpg.de/wetter/
Electricity	321	1 hour	7:1:2	https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
Splits are chronological, and the standardisation statistics are fitted on the training split alone.

Protocol
Lookback L = 96, horizons H ∈ {96, 192, 336, 720}, multivariate, MSE and MAE on standardised data, plus the Per-Band Spectral Error (PBSE) diagnostic. Seeds 2021/2022/2023.

Tests
pytest tests -q
The suite checks the parallel scan against a sequential reference in both value and gradient, asserts BIBO stability of the BR-S6 recurrence, and verifies that the learnable band masks form a partition of unity.

License
MIT, see LICENSE. Dataset licences belong to their original providers.
