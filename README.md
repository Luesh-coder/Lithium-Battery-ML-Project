# Early Prediction of Li-Ion Battery Cycle Life with Uncertainty Quantification

EEL 5825 course project. The goal is to predict a cell's cycle life (cycles until capacity
falls to 80% of nominal) from its first 100, 50, 20, or 10 cycles, with calibrated
prediction intervals. The data is the 124-cell LFP/graphite fast-charging dataset from
Severson et al. (2019). The full proposal is in [reports/proposal.pdf](reports/proposal.pdf).

## Project layout

```
├── colab/colab_setup.ipynb     run on Google Colab (no venv; data and results on Drive)
├── configs/default.yaml        all paths, windows, and hyperparameters
├── data/
│   ├── raw/                    the 3 batch .mat files (download; see data/README.md)
│   └── preprocessed/           cells.pkl + cells_summary.csv (from scripts/preprocess.py)
├── notebooks/                  exploration and figures for the report
├── reports/                    proposal and final report
├── results/
│   ├── figures/
│   ├── metrics/                CSV scores and predictions from each script
│   └── models/                 saved checkpoints
├── scripts/                    entry points, run in order
│   ├── preprocess.py           raw .mat -> cleaned 124-cell dataset
│   ├── train_baselines.py      elastic net / random forest / gradient boosting
│   ├── plot_baselines.py       result figures -> results/figures/
│   ├── train_cnn.py            1D CNN on delta Q(V) curves (prototype)
│   ├── run_uncertainty.py      prediction intervals: Gaussian process and deep ensemble
│   ├── plot_uncertainty.py     interval scores table + calibration and interval figures
│   └── diagnose_shift.py       which features shift in batch 3 and bias the GP
├── src/battery_ml/             importable package used by scripts and notebooks
│   ├── config.py
│   ├── data/                   loader.py (h5py reader + cleaning), splits.py
│   ├── features/               severson.py (variance/discharge/full), curves.py
│   ├── models/                 baselines.py, cnn.py, gaussian_process.py, deep_ensemble.py
│   └── evaluation/             metrics.py (RMSE, MAPE, coverage, width, interval score),
│                               calibration.py (scores for Gaussian predictions), plots.py
└── tests/                      pytest suite (runs on synthetic data, no download needed)
```

## Setup (Windows, PowerShell)

Use Python 3.12. PyTorch does not reliably ship wheels for the newest Python release.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CUDA build of PyTorch (RTX 50-series needs CUDA 12.8 or newer)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
pytest
```

If PowerShell blocks `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call
`.venv\Scripts\python.exe` directly.

## Setup (Google Colab)

Open [`colab/colab_setup.ipynb`](colab/colab_setup.ipynb) in Colab (**File → Open notebook →
GitHub**) and choose a T4 GPU runtime (**Runtime → Change runtime type → T4 GPU**). Don't
create a venv there. Colab's Python already has the GPU build of PyTorch and
the other dependencies, so the notebook only runs `pip install -e .`.

1. **Cell 1 (every session)** clones or pulls the repo, installs the package, checks for the
   GPU, and runs the tests.
   Colab's disk is wiped when the runtime disconnects, so it also links `data/preprocessed/`
   and `results/` to `MyDrive/battery-ml/` on Google Drive.
2. **Cell 2 (first session only)** downloads the raw data (8.3 GB) to the Colab disk and runs
   `scripts/preprocess.py`. Once `cells.pkl` is on Drive, it skips itself.
3. **Cell 3** runs the baselines.
4. **Cell 4** trains the 1D CNN.
5. **Cell 5** fits the Gaussian process, scores its prediction intervals, and plots their calibration.
6. **Cell 6** finds which features shift in batch 3 and which of them bias the GP there.
7. **Cell 7** trains the deep ensembles on the GPU and plots them next to the GP.

Edit code on your own machine and push. Cell 1 pulls the latest commit.

## Running the pipeline

1. **Download the data** into `data/raw/` (see [data/README.md](data/README.md)).
2. **Preprocess** (reads each HDF5 file once; takes a few minutes):
   ```powershell
   python scripts/preprocess.py
   ```
3. **Baselines and the early-prediction study** (every window in the config):
   ```powershell
   python scripts/train_baselines.py --feature-set variance
   python scripts/train_baselines.py --feature-set full --windows 100 50
   ```
   Scores go to `results/metrics/baselines_<feature-set>.csv`. Plot them (PNG + PDF in
   `results/figures/`) with:
   ```powershell
   python scripts/plot_baselines.py --window 100
   ```
4. **1D CNN** on ΔQ(V) curves, optionally with a Severson feature set in its dense head:
   ```powershell
   python scripts/train_cnn.py --windows 100
   python scripts/train_cnn.py --windows 100 --scalar-features full
   ```
   Scores go to `results/metrics/cnn.csv` (or `cnn_<feature-set>.csv`), with per-cell
   predictions, a per-epoch loss history, and checkpoints in `results/models/`. The
   settings are under `cnn:` in `configs/default.yaml`.
5. **Uncertainty.** A Gaussian process on each Severson feature set, with 95% prediction
   intervals:
   ```powershell
   python scripts/run_uncertainty.py --windows 100
   python scripts/run_uncertainty.py --windows 100 50 --feature-sets variance full
   ```
   For every cell the GP predicts a Gaussian over log10 cycle life. `evaluation.score_gaussian`
   scores it: RMSE and MAPE of the median; coverage, mean width and interval score [4] of the
   95% interval; negative log-likelihood; and the mean and SD of the standardized residuals
   (`z_mean` ≈ 0 and `z_sd` ≈ 1 when calibrated). Scores go to
   `results/metrics/gp_<feature-set>.csv`, per-cell predictions (with `mu` and `sigma`) to
   `..._predictions.csv`, and the fitted kernel to `..._kernel.csv`. The settings are under
   `gaussian_process:` in `configs/default.yaml`. Compare the runs and plot calibration
   curves and test-cell intervals (`results/figures/uncertainty_w100_*`) with:
   ```powershell
   python scripts/plot_uncertainty.py --window 100
   ```
   The deep ensemble [3] trains 5 CNNs (`uncertainty.ensemble_size`) on the ΔQ(V) curves, each
   with a Severson feature set in its dense head, a mean and a variance output, and the
   Gaussian NLL loss. Each member has its own seed, so each holds out different training
   cells for early stopping. That first round only picks the training length, the median of
   the members' best epochs. Every member is then retrained on all training cells for that
   many epochs (`deep_ensemble.refit`), so no member is stuck with an unlucky fold. It
   predicts the mixture of the members' Gaussians and returns the same `(mu, sigma)` as the
   GP (`predict_gaussian`), so `score_gaussian` scores both the same way and
   `plot_uncertainty.py` puts them side by side, a row per method:
   ```powershell
   python scripts/run_uncertainty.py --windows 100 --methods deep_ensemble
   python scripts/run_uncertainty.py --windows 100 --methods deep_ensemble --feature-sets none   # curves only
   ```
   It is trained `deep_ensemble.repeats` times (3) with different seeds. The first run fills
   the files below, and `..._repeats.csv` scores every run, so you can see how much the
   scores move between runs. Its predictions also split each cell's SD into `sigma_aleatoric`
   (the noise the members expect) and `sigma_epistemic` (their disagreement).
   `..._members.csv` scores each member alone and `..._history.csv` has the NLL per epoch.
   The settings are under `deep_ensemble:` and `cnn:` in `configs/default.yaml`.

   To see why a model is biased on batch 3, compare each feature's batch-3 values with the
   training range and refit the GP leaving one feature, or one group of related features, out
   at a time:
   ```powershell
   python scripts/diagnose_shift.py --window 100 --feature-set full
   python scripts/diagnose_shift.py --window 100 --drop-group min_ir qd_cycle2 qd_fade_intercept
   ```

## Mapping to the proposal

| Proposal | Where | Status |
|---|---|---|
| Data processing | `data/loader.py`, `scripts/preprocess.py` | ready |
| Original train / primary / secondary test splits from [1] | `data/splits.py` | ready |
| ΔQ(V) variance feature (plus discharge and full sets from [1]) | `features/severson.py` | ready |
| 1. Elastic net, random forest, gradient boosting | `models/baselines.py`, `scripts/train_baselines.py` | ready |
| 2. 1D CNN on Q(V) curves | `models/cnn.py`, `scripts/train_cnn.py` | prototype |
| 3. Early prediction with 100 / 50 / 20 / 10 cycles | `windows:` in `configs/default.yaml` | ready for baselines |
| 4. Gaussian process vs deep ensembles | `models/gaussian_process.py`, `models/deep_ensemble.py`, `scripts/run_uncertainty.py` | ready |
| RMSE, MAPE, interval coverage and width | `evaluation/metrics.py` | ready |
| Calibration: coverage curves, NLL, interval score [4] | `evaluation/calibration.py`, `scripts/plot_uncertainty.py` | ready |

## Notes

- **Splits.** Train has 41 cells, primary test 43, secondary test 40, following [1].
  Severson et al. also report primary-test results with one outlier cell removed. That
  cell is b2c1, which reaches 80% capacity after 148 cycles. Our primary test set keeps
  it, so compare against their non-parenthetical numbers.
- **Target.** Models regress log10(cycle life) by default (`features.log_target`), and
  metrics are computed after converting back to cycles.
- **QD glitches (a deviation from [1]).** The summary discharge capacity of b1c0 and b1c18
  (primary test) has a one-cycle logging spike (1.54 Ah at cycle 12 and 2.88 Ah at cycle
  40, against about 1.07 Ah). Left in, it sets `qd_max_minus_cycle2` and tilts the fade fit.
  Before any QD feature is computed, `features.clean_qd` replaces each cycle that is more than
  5% away from the median of its 4 neighbors with that median. It sees only cycles 2 to the
  window's last cycle, the ones the features use (batch 1 logs cycle 1 as 0 Ah).
  `train_baselines.py` lists every value it replaced.
- **Repeatability.** CNN training uses deterministic GPU kernels, so a seed gives the same
  network on the same GPU and software. The deep ensemble is trained 3 times with different
  seeds (`deep_ensemble.repeats`), and `deep_ensemble_<set>_repeats.csv` gives the
  run-to-run spread of its scores.
- **Shorter windows.** The reference cycles for the 50, 20, and 10-cycle windows in
  `configs/default.yaml` are placeholders. Choose and justify them in the report.

## References

1. K. A. Severson et al., "Data-driven prediction of battery cycle life before capacity
   degradation," *Nature Energy*, vol. 4, pp. 383–391, 2019.
2. P. M. Attia et al., "Closed-loop optimization of fast-charging protocols for batteries
   with machine learning," *Nature*, vol. 578, pp. 397–402, 2020.
3. B. Lakshminarayanan, A. Pritzel, C. Blundell, "Simple and scalable predictive
   uncertainty estimation using deep ensembles," *NeurIPS*, 2017.
4. T. Gneiting and A. E. Raftery, "Strictly proper scoring rules, prediction, and
   estimation," *Journal of the American Statistical Association*, vol. 102, no. 477,
   pp. 359–378, 2007.
