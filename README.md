# GROUP55_CENG313

Course project for CENG313 Introduction to Data Science, built on the Kaggle competition
[DRW - Crypto Market Prediction](https://www.kaggle.com/competitions/drw-crypto-market-prediction).

**Group ID: 55**

## Team

| Name | Student ID | GitHub |
|---|---|---|
| Mehmet Efe ER | 24118080012 | [zreik-blanc](https://github.com/zreik-blanc) |

## Notebooks

| Assignment | Notebook | View |
|---|---|---|
| 1: EDA and baseline | [`assignment1_eda_baseline.ipynb`](assignment1_eda_baseline.ipynb) | [nbviewer](https://nbviewer.org/github/ceng313-2026/GROUP55_CENG313/blob/main/assignment1_eda_baseline.ipynb) · [Colab](https://colab.research.google.com/github/ceng313-2026/GROUP55_CENG313/blob/main/assignment1_eda_baseline.ipynb) |
| 2: proposed solution | [`assignment2_solution.ipynb`](assignment2_solution.ipynb) | [nbviewer](https://nbviewer.org/github/ceng313-2026/GROUP55_CENG313/blob/main/assignment2_solution.ipynb) · [Colab](https://colab.research.google.com/github/ceng313-2026/GROUP55_CENG313/blob/main/assignment2_solution.ipynb) |

**Current Kaggle score** (late submissions, the competition is closed): the Assignment 2 blend scores **0.05555** private
and **0.05446** public. The best single submission is the final ridge with **0.07481** private and **0.05484** public.
The Assignment 1 baselines reached 0.04760 private (ridge) and 0.05259 public (LightGBM). Screenshots in
[`submissions/`](submissions).

## Competition

DRW asks for a prediction of short-term crypto price movement from minute-level market data.
Each row is one minute. The target `label` is an anonymized measure of the future price move.
Submissions are scored by the **Pearson correlation** between predictions and the true labels.
The competition is closed, so our scores come from late submissions.

## Dataset

| File | Rows | Content |
|---|---|---|
| `train.parquet` | 525,886 | one row per minute, 2023-03-01 to 2024-02-29; timestamp index, 5 market features, `X1`..`X780`, `label` |
| `test.parquet` | 538,150 | `ID` index, same features, timestamps masked; `label` is a placeholder |
| `sample_submission.csv` | 538,150 | `ID`, `prediction` |

The five public market features are `bid_qty`, `ask_qty`, `buy_qty`, `sell_qty` and `volume`.
The 780 `X*` columns are proprietary DRW features with no documentation.

## Approach

### Assignment 1: EDA and baselines (`assignment1_eda_baseline.ipynb`)

The notebook follows the course structure: problem definition, data overview, exploratory data analysis (target,
market features, anonymized features, outliers, train/test drift, time structure), preprocessing, baseline models,
Kaggle submission and conclusion. Every plot is followed by a written interpretation.

- Baselines are evaluated on a **chronological** holdout (last 20% of the training period) with a one-day gap before it,
  never a shuffled split, because the target is a future price move and stays autocorrelated for about an hour.
- Memory is kept within a free Google Colab runtime: parquet files are read in column groups, feature matrices are
  built once per split in row-major order, and ridge is solved by Cholesky in float64 (in float32 the Gram matrix of
  these collinear features is not positive definite and scikit-learn falls back to a full SVD needing over 10 GB).

| Baseline | Description |
|---|---|
| `constant_mean` | predicts the training mean (zero-information reference) |
| `ridge` | standardized features, ridge regression (float64, Cholesky solver) |
| `lightgbm` | gradient boosted trees on all features |

### Assignment 2: proposed solution (`assignment2_solution.ipynb`)

The notebook tests the ideas that came out of the Assignment 1 EDA one at a time, keeps the ones that hold up and
reports the ones that do not. Every plot is followed by a written interpretation. The data is used in three layers so
that the final comparison stays honest:

- **Development set** (first 80% of the training period): every decision is made here with forward-chaining
  cross-validation, four consecutive validation blocks, each predicted by a model fitted only on earlier rows, with a
  one-day gap (`src.data.time_folds`, `src.models.cv_pearson`).
- **Holdout** (last 20%): used once at the end, to compare the final solution with the Assignment 1 baselines on the
  same rows.
- **Kaggle test set**: late submission.

Every choice follows one rule (`src.utils.best_candidate`): the highest cross-validated mean among candidates whose
worst fold is no worse than the current reference.

| Step | ridge (mean of 4 folds) | LightGBM (mean of 4 folds) |
|---|---|---|
| Assignment 1 baselines | 0.0554 | 0.0949 |
| Ridge penalty tuned (alpha 1 to 100,000) | 0.1185 | |
| Drifting features removed (drift AUC above 0.75 for ridge, above 0.65 for LightGBM) | 0.1261 | 0.1205 |
| Near-duplicate features pruned for ridge (765 to 408 features), penalty raised to 300,000 | 0.1423 | |
| Outlier clipping for ridge | not adopted, it lowered the score | |
| Early stopping for LightGBM | | not adopted, it stopped after 2 to 60 trees (0.0654) |
| LightGBM with 300 trees, predictions averaged over 3 random seeds | | 0.1274 |
| Stronger LightGBM regularization (`reg_lambda`, `subsample`) | | not adopted, the worst period got worse |

Blending the two models with equal weights after scaling (`src.utils.blend`) gives a cross-validated mean of **0.1576**
with a worst fold of 0.0868, better than either model alone on both counts.

**Final solution:** an equal blend of ridge (penalty 300,000, 408 features) and LightGBM (300 trees, 725 features,
average of 3 seeds). It was fixed on the development set before the holdout or any test score was looked at.

## Results

### Assignment 2: final solution against the baselines

| Model | Cross-validation mean | Holdout | Weakest of four holdout blocks | Kaggle public | Kaggle private |
|---|---|---|---|---|---|
| baseline ridge | 0.0554 | 0.0958 | 0.0191 | 0.02441 | 0.04760 |
| baseline LightGBM | 0.0949 | 0.0536 | -0.0604 | 0.05259 | 0.03384 |
| final ridge | 0.1423 | 0.0906 | 0.0053 | 0.05484 | 0.07481 |
| final LightGBM | 0.1274 | 0.0771 | -0.0031 | 0.04183 | 0.02288 |
| **final blend** | 0.1576 | 0.0928 | 0.0615 | 0.05446 | 0.05555 |

Holdout scores come from models fitted on the development set, with the baselines scored on the same rows. Kaggle
scores are late submissions of the same models refit on the full training set.

- **Kaggle test set.** The final blend is above both baselines on both parts, by a small margin on the public part and
  by 17% on the private part. The gain comes from the linear model: the final ridge more than doubles the baseline
  ridge on the public part and is 57% higher on the private part. The final LightGBM is below its baseline on both
  parts.
- **Holdout.** The blend is clearly above the LightGBM baseline and level with the ridge baseline (0.0928 against
  0.0958, a gap far smaller than the variation between blocks of the same holdout).
- **Stability.** The blend's weakest holdout block scores 0.0615, where the baselines fall to 0.0191 and -0.0604. Its
  public and private scores are nearly equal, while every single model differs between the two parts by a factor of
  1.4 to 2.
- **Cross-validation overstated the gain.** About fifty candidate settings were compared on the same four folds, so
  the winners look better there (0.1576) than on later data. This is why the holdout was kept untouched.
- **The blend stays the final solution.** The final ridge alone scores higher on Kaggle, but choosing a model by its
  test score would make that score meaningless. Nothing was changed after the holdout check or after the submissions.

Limitations: the three changes to LightGBM were submitted only together, so the test scores cannot say which of them
hurts. The drift score uses the unlabeled test features, which fits the feature selection to this test period. No new
features were built. All scores are small, so differences in the third decimal are within the noise.

### Assignment 1: baselines and EDA findings

| Model | Holdout Pearson | Kaggle public | Kaggle private |
|---|---|---|---|
| `constant_mean` | 0.0000 | 0.00000 | 0.00000 |
| `ridge` | 0.0958 | 0.02441 | 0.04760 |
| `lightgbm` | 0.0536 | 0.05259 | 0.03384 |

Holdout is the last 20% of the training period (2023-12-18 to 2024-02-29), with the day before it dropped from the fit set.
Kaggle scores are late submissions of the same models refit on the full training set. Ridge is the stronger baseline on the
holdout and on the private score, LightGBM on the public score. Both stay below 0.1 Pearson, so the usable signal is weak.

Main findings of the EDA (details and plots in the notebook):

- The data is clean: no missing or infinite values, no constant columns, no duplicate rows or timestamps. The minute grid is 99.8% complete
  (273 gaps, 1,154 missing minutes, the longest 35 minutes).
- `label` is heavy-tailed (kurtosis 16) and strongly autocorrelated (0.98 at 1 minute, 0.61 at 30 minutes, about 0 at 1 day),
  so a shuffled split leaks the future. All validation is chronological.
- The five market features and the imbalance ratios derived from them have almost no linear relation to the target (|Pearson| < 0.02).
- The 780 `X` features are roughly standardized, individually weak (max |Pearson| 0.09) and highly redundant (113 pairs above 0.99).
- Train and test are trivially separable (adversarial validation AUC 1.00). The separation is concentrated in a small group
  of `X` features whose level shifts between the periods (`X772` alone reaches AUC 0.99, six features exceed 0.9), and test
  volume is about 35% lower. This regime change may be part of why holdout scores do not carry over one-to-one to Kaggle.

## How to run

**Google Colab.** Open the notebook, run the first cell. It clones this repository, asks you to upload your
Kaggle API credential (from Kaggle > Settings > API: either the `kaggle.json` file or a text file containing an API
token) and downloads the competition data. You must have accepted the competition rules on Kaggle.

**Locally.** Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`).
Without uv, `pip install -r requirements.txt` installs the same packages and the commands below run without the `uv run` prefix.

The Kaggle CLI reads your credential from `~/.kaggle/kaggle.json` or `~/.kaggle/access_token`.

```bash
uv sync
uv run kaggle competitions download -c drw-crypto-market-prediction -p data && unzip -o data/*.zip -d data
uv run python tests/test_src.py
uv run jupyter notebook assignment1_eda_baseline.ipynb   # or assignment2_solution.ipynb
```

A full run of the Assignment 2 notebook fits about 190 models. On an 11-core laptop it takes 40 to 48 minutes and uses
up to 12 GB of memory. On the two CPUs of a free Colab runtime the estimate is several hours, and memory there is close
to the limit, so a local run is recommended. The committed notebook contains all outputs of a full local run.

Reusable code lives in `src/`: `data.py` (memory-efficient loading, column groups, chronological split, forward-chaining
folds, near-duplicate pruning), `eda.py` (minute-grid coverage, feature redundancy, adversarial validation, per-feature
drift score), `models.py` (baseline registry, cross-validation loops, early-stopped LightGBM), `utils.py` (Pearson
metric, submission writer, decision rule, blending). `tests/test_src.py` is a smoke test on synthetic data.

## Progress log

| Date | Work |
|---|---|
| 2026-11-04 | Repository structure, uv project, `src` modules (data loading, chronological split, baseline registry, metric), smoke test |
| 2026-11-05 | EDA notebook and `src/eda.py` helpers: data quality, target behaviour, market and anonymized features, train/test drift, time patterns |
| 2026-11-06 | Baselines added to the notebook, holdout evaluation, late submissions to Kaggle, results written up |
| 2026-11-08 | Tested in Google Colab and reduced memory use: column-wise loading, row-first sampling, float64 Cholesky ridge |
| 2026-11-11 | Notebook reorganized into the course structure, written interpretation after every plot, outlier analysis and preprocessing section added, `requirements.txt` |
| 2026-12-05 | Assignment 2 started: forward-chaining cross-validation in `src`, baselines re-scored over four time periods |
| 2026-12-11 | Ridge penalty tuned by cross-validation, per-feature drift score (`src.eda.drift_auc`), drifting features removed for both models |
| 2026-12-13 | Near-duplicate features pruned for the linear model (`src.data.prune_correlated`), penalty re-tuned, outlier clipping tested and rejected |
| 2026-12-17 | LightGBM: early stopping tested and rejected, score per tree count (`src.models.cv_pearson_by_trees`), seed-to-seed spread measured, predictions averaged over seeds |
| 2026-12-21 | Ridge and LightGBM blended (`src.utils.blend`), final comparison with the baselines on the untouched holdout, three late submissions to Kaggle and their scores recorded, conclusion written |

## Kaggle submission history

| Date | Submission | Public score | Private score | Status |
|---|---|---|---|---|
| 2026-11-06 | `constant_mean.csv`, Assignment 1 baseline | 0.00000 | 0.00000 | Complete (after deadline) |
| 2026-11-06 | `lightgbm.csv`, Assignment 1 baseline | 0.05259 | 0.03384 | Complete (after deadline) |
| 2026-11-06 | `ridge.csv`, Assignment 1 baseline | 0.02441 | 0.04760 | Complete (after deadline) |
| 2026-12-21 | `a2_ridge.csv`, final ridge | 0.05484 | 0.07481 | Complete (after deadline) |
| 2026-12-21 | `a2_lightgbm.csv`, final LightGBM | 0.04183 | 0.02288 | Complete (after deadline) |
| 2026-12-21 | `a2_blend.csv`, final blend | 0.05446 | 0.05555 | Complete (after deadline) |
