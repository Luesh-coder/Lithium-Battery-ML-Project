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
│   ├── choose_reference.py     each window's reference cycle, by CV on the training cells
│   ├── train_baselines.py      elastic net / random forest / gradient boosting
│   ├── plot_baselines.py       result figures -> results/figures/
│   ├── train_cnn.py            1D CNN on delta Q(V) curves (prototype)
│   ├── run_uncertainty.py      prediction intervals: Gaussian process and deep ensemble
│   ├── plot_uncertainty.py     interval scores table + calibration and interval figures
│   ├── plot_windows.py         every method's test scores against the number of cycles used
│   └── diagnose_shift.py       which features shift in batch 3 and bias the GP
├── src/battery_ml/             importable package used by scripts and notebooks
│   ├── config.py
│   ├── data/                   loader.py (h5py reader + cleaning), splits.py
│   ├── features/               severson.py (variance/discharge/full), curves.py,
│   │                           reference.py (reference-cycle scan)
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
3. **Cell 3** chooses each window's reference cycle from the training cells, then runs the
   baselines on every window.
4. **Cell 4** trains the 1D CNN on every window.
5. **Cell 5** fits the Gaussian process on every window, scores its prediction intervals, and
   plots their calibration.
6. **Cell 6** finds which features shift in batch 3 and which of them bias the GP there.
7. **Cell 7** trains the deep ensembles on the GPU, plots them next to the GP, and compares every
   method across the 100 / 50 / 20 / 10-cycle windows.

Edit code on your own machine and push. Cell 1 pulls the latest commit.

## Running the pipeline

1. **Download the data** into `data/raw/` (see [data/README.md](data/README.md)).
2. **Preprocess** (reads each HDF5 file once; takes a few minutes):
   ```powershell
   python scripts/preprocess.py
   ```
3. **Reference cycles.** Each window's features come from ΔQ(V) = Q_last(V) − Q_ref(V). [1]
   uses ref = 10 for the 100-cycle window and has no rule for shorter ones, so choose those from
   the training cells:
   ```powershell
   python scripts/choose_reference.py
   ```
   For each window it scores every ref in 2..last−1 by repeated 5-fold cross-validation
   (`reference_selection:` in the config) of the one-feature variance model on the 41 training
   cells, in log10 cycle life. It picks the earliest ref within one standard error of the lowest
   CV error [5] (see Notes). It prints the choice next to the ref in the config, writes
   `results/metrics/reference_scan.csv` and `results/figures/reference_scan.{png,pdf}`, and
   leaves the config alone: copy the refs you accept into `windows:` (the config already holds
   the ones it chose on the real data).
4. **Baselines and the early-prediction study** (every window in the config):
   ```powershell
   python scripts/train_baselines.py --feature-set variance
   python scripts/train_baselines.py --feature-set full --windows 100 50
   ```
   Scores go to `results/metrics/baselines_<feature-set>.csv`. Plot them (PNG + PDF in
   `results/figures/`) with:
   ```powershell
   python scripts/plot_baselines.py --window 100
   ```
5. **1D CNN** on ΔQ(V) curves, optionally with a Severson feature set in its dense head:
   ```powershell
   python scripts/train_cnn.py
   python scripts/train_cnn.py --windows 100 --scalar-features full
   ```
   Scores go to `results/metrics/cnn.csv` (or `cnn_<feature-set>.csv`), with per-cell
   predictions, a per-epoch loss history, and checkpoints in `results/models/`. The
   settings are under `cnn:` in `configs/default.yaml`.
6. **Uncertainty.** A Gaussian process on each Severson feature set, with 95% prediction
   intervals:
   ```powershell
   python scripts/run_uncertainty.py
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
   python scripts/run_uncertainty.py --methods deep_ensemble
   python scripts/run_uncertainty.py --windows 100 --methods deep_ensemble --feature-sets none   # curves only
   ```
   It is trained `deep_ensemble.repeats` times (3) with different seeds. The first run fills
   the files below, and `..._repeats.csv` scores every run, so you can see how much the
   scores move between runs. Its predictions also split each cell's SD into `sigma_aleatoric`
   (the noise the members expect) and `sigma_epistemic` (their disagreement).
   `..._members.csv` scores each member alone and `..._history.csv` has the NLL per epoch.
   The settings are under `deep_ensemble:` and `cnn:` in `configs/default.yaml`.

   Compare the elastic net, the GP and the ensemble across the windows: test RMSE, interval
   score, coverage and NLL against the number of cycles used, a row per method and a column per
   feature set (`results/figures/windows_*`), with the SD over the ensemble's runs as error bars:
   ```powershell
   python scripts/plot_windows.py
   ```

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
| 3. Early prediction with 100 / 50 / 20 / 10 cycles | `windows:` in `configs/default.yaml`, `scripts/choose_reference.py`, `scripts/plot_windows.py` | ready; reference cycles chosen on the training cells |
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
- **Reference cycles (a choice [1] doesn't make).** The 100-cycle window keeps ref = 10 from
  [1], so its results stay comparable with Table 1 of [1]. For the 50, 20 and 10-cycle windows,
  `scripts/choose_reference.py` picks ref from the training cells only, so no test data enters
  the choice. The variance model's CV error is flat over wide ranges of ref, where its lowest
  point is decided by noise, so the scan uses the one-standard-error rule [5]: the earliest ref
  whose CV error is within one standard error of the lowest. [5] takes the simplest model within
  one SE. Here the tie-break is the earliest ref, which leaves the most cycles of fade between
  the two curves. Every ref is scored on the same folds, so the standard error is that of the
  paired, per-cell difference from the lowest ref. Cycle 1 is never a candidate, because its
  Q(V) curve is missing in batch 1.

  The CV error is measured in log10 cycle life, the scale the model is fit on (and the one the
  elastic net's own CV uses). In cycles, the longest-lived training cell (b1c1, 2160 cycles)
  carries 40–80% of the squared error at most refs. The paired standard error then breaks: a
  ref whose extra error comes from one cell has mean and standard error equal, so it passes the
  rule however large that error is. A first scan in cycles picked ref 27 for the 100-cycle
  window (CV RMSE 130 cycles) over ref 10 (108) for that reason.

  Chosen refs (CV RMSE in log10 cycle life; predicting the mean scores 0.166): 50 cycles ref 21
  (0.076), 20 cycles ref 5 (0.133), 10 cycles ref 9 (0.138). At 20 and 10 cycles the variance
  feature carries little information. At 100 cycles the scan would pick ref 18 (0.062, against
  0.072 for ref 10).
- **Corrupt Q(V) curves.** A few interpolated discharge curves are logging errors, tens of Ah
  away from the neighbouring cycles (capacity is about 1.1 Ah): b1c3 and b1c4 at cycle 12,
  b1c20 and b1c21 at cycle 13, and b1c36 at cycle 73 (1.5 Ah). The typical cycle-to-cycle
  difference is 0.002 Ah. Every model reads only the curves at a window's ref and last cycle,
  and no configured window uses these cycles; the reference scan shows them as spikes.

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
5. T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2nd ed.,
   Springer, 2009, Sec. 7.10 (cross-validation and the one-standard-error rule).
