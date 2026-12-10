# Explainable Diabetes Classification

**Benchmarking classical machine learning, deep learning, and tabular foundation models on the Kaggle Diabetes Prediction Dataset — under a leakage-controlled protocol.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samihaislam1211/CISC5800-Diabetes-Pred/blob/main/Diabetes_Kaggle100k_Classification.ipynb)

Course project for **CISC 5800 Machine Learning**, Fordham University (Fall 2026).
Author: **Samiha Islam** (si51@fordham.edu)

---

## Overview

This repository contains one Jupyter notebook that trains, tunes, evaluates, and explains **16 models** for binary diabetes classification (diabetic vs. non-diabetic) from eight routinely collected attributes:

`gender` · `age` · `hypertension` · `heart_disease` · `smoking_history` · `bmi` · `HbA1c_level` · `blood_glucose_level`

The emphasis is on **trustworthy evaluation**: every preprocessing, feature-selection, tuning, and thresholding step is fitted on training data only, and the held-out test set is used for reporting alone.

## Dataset

[Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) (Kaggle, `iammustafatz`) — 100,000 records, 8 attributes, binary target, 8.5% positive, no missing values. The dataset is **not included** in this repository; the notebook downloads it automatically with `kagglehub` (or loads a local `diabetes_prediction_dataset.csv`).

> **Note:** The original collection source of this dataset is not documented, and its labels do not follow clinical diagnostic thresholds (e.g., prevalence is only 7.6% at HbA1c = 6.5%). Results should not be generalized to real patient populations without external validation.

## Leakage-control protocol

1. **3,854 exact duplicates removed before splitting** (96,146 records remain), so no identical record can appear in both train and test.
2. One-hot encoding with a **fixed category list** (learns no statistics) → 15 features.
3. **Stratified 80/20 split** (seed 42): 76,916 training / 19,230 test records.
4. EDA on the **training set only**.
5. Feature selection implemented as a scikit-learn transformer inside a `Pipeline`, so scores are **recomputed in every CV fold**.
6. **GridSearchCV with stratified 5-fold CV** for every trainable model; selection by CV ROC-AUC, never by test scores.
7. **F1-optimal decision thresholds** chosen from out-of-fold training predictions (classical ML) or a training-set validation slice (deep and tabular models).
8. TabPFN / TabICL context is drawn from the training set only; test records are never used as context.

## Models

| Family | Models |
|---|---|
| Classical ML (8) | Logistic Regression, Gaussian Naive Bayes, k-NN, Linear SVM, Decision Tree, Random Forest, XGBoost, LightGBM |
| Ensembles (2) | Hard majority vote of the top-3 and top-5 classical models (ranked by CV ROC-AUC) |
| Deep learning (3) | Shallow ANN, deep MLP (BatchNorm + Dropout), 1D-CNN |
| Tabular models (3) | TabM, TabPFN, TabICL |

**Feature selection compared:** Information Gain, Gain Ratio, Chi-square, Mutual Information, Correlation-based Feature Selection (CFS), Fisher score — each at k ∈ {4, 6, 8, 11}. Feature selection is applied to the classical ML models only; deep and tabular models receive all 15 features.

**Explainability:** LIME (local) and permutation feature importance (global) for the best classical model.

## Key results (held-out test set)

| Model | Accuracy (%) | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| **XGBoost** (best classical) | 97.13 | 0.9584 | **0.7058** | 0.8129 | **0.9781** | 0.9794 |
| LightGBM | 97.17 | 0.9698 | 0.7005 | 0.8134 | 0.9772 | 0.9788 |
| Voting (top-5) | **97.19** | 0.9769 | 0.6981 | **0.8143** | 0.9767 | – |
| CNN (best deep) | 97.04 | 0.9482 | 0.7022 | 0.8069 | 0.9738 | 0.9763 |
| TabPFN (best tabular) | 97.16 | **0.9974** | 0.6798 | 0.8086 | **0.9781** | **0.9796** |
| TabICL | 97.00 | 0.9395 | 0.7052 | 0.8057 | 0.9770 | 0.9785 |

Main findings:

- **Information Gain with 11 features** matched the full 15-feature set (CV ROC-AUC 0.9623); at k = 11 all six techniques were within 0.0003 of each other.
- **XGBoost** was the best classical model; **TabPFN** matched its test ROC-AUC with no hyperparameter tuning, but needs a GPU and took ~8× longer.
- **HbA1c and blood glucose dominate** the predictions (permutation importance: −0.140 and −0.097 ROC-AUC when shuffled).
- **Every model's recall levels off near 0.70** because of the label structure: records with HbA1c ≥ 6.8% or glucose ≥ 220 mg/dL are always diabetic (two thirds of all diabetics), records with HbA1c ≤ 5.0% or glucose ≤ 100 mg/dL are never diabetic, and in between the prevalence is a flat 7.4%. All 499 false negatives of XGBoost fall in that intermediate range.

## How to run

### Google Colab (recommended)

1. Open the notebook in Colab (badge above) and select **Runtime → Change runtime type → T4 GPU**.
2. **TabPFN license token (optional):** TabPFN v3.5 needs a free token from [Prior Labs](https://priorlabs.ai). Add it as a Colab secret named `TABPFN_TOKEN` (🔑 icon in the left sidebar), or paste it when prompted. Without a token, the notebook falls back to TabPFN v2.
3. **Run all.** The first cell installs the required packages; the dataset is downloaded through `kagglehub`.

Expected runtime: roughly **1.5–2 hours on a T4 GPU**. Classical ML runs on CPU; TabM, TabPFN, and TabICL need the GPU.

### Local

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm lime kagglehub torch tabm tabpfn tabicl jupyter
jupyter notebook Diabetes_Kaggle100k_Classification.ipynb
```

Place `diabetes_prediction_dataset.csv` next to the notebook if `kagglehub` is not configured. A CUDA GPU is strongly recommended for the deep and tabular models.

### Configuration

All settings are in the configuration block of Section 1, e.g.:

| Setting | Default | Purpose |
|---|---|---|
| `SEED` | 42 | Split, CV folds, and model seeds |
| `CV_FOLDS` | 5 | Stratified k-fold CV for tuning and ranking |
| `FS_METHODS`, `FS_K_GRID` | 6 methods, {4, 6, 8, 11} | Feature-selection comparison |
| `RUN_TABPFN`, `RUN_TABICL`, `RUN_TABM` | `True` | Switch the tabular models on/off |
| `TABPFN_VERSION` | `"v3.5"` | TabPFN weights (needs token) |
| `ICL_CV` | `True` | 5-fold CV for TabPFN/TabICL (set `False` to save time) |

## Notebook structure

| Section | Content |
|---|---|
| 1 | Setup, configuration, TabPFN token |
| 2–4 | Data loading, de-duplication and encoding, stratified train–test split |
| 5 | Exploratory analysis (training set only) |
| 6–7 | Leakage-safe feature-selection transformers and their comparison |
| 8–9 | Classical ML (GridSearchCV, learning curves) and voting ensembles |
| 10 | Deep learning (ANN, MLP, 1D-CNN) and tabular models (TabM, TabPFN, TabICL) |
| 11 | Final evaluation of all 16 models on the held-out test set |
| 12–13 | Model selected for explanation; permutation importance and LIME |
| 14 | Every number and figure used in the written report (label structure, error analysis, Table V, hyperparameters) |
| 15 | Leakage checklist and export of all results |

## Outputs

Running the notebook creates a `results/` folder (zipped and downloaded at the end in Colab) containing:

- `test_results.csv`, `summary_all_models.csv`, `cv5_summary_all_models.csv` — metrics for all models
- `gridsearch_<model>.csv`, `cv_folds_<model>.csv`, `hyperparameters.csv` — tuning details
- `fs_cv_auc.csv`, `fs_selected_features.csv`, `fs_effect_XGBoost.csv` — feature selection
- `pfi_test.csv`, `lime_vs_pfi.csv` — explainability
- `model_<name>.joblib` — fitted classical ML models
- `report_figures/` — all figures of the report (standard matplotlib colours; edit `PALETTE` in Section 14 to restyle)
- `run_config.json` — seed, split sizes, chosen feature-selection method and k, TabPFN version and context sizes

## Limitations

- Single random split and seed; hyperparameters selected by non-nested CV, so the CV scores of the chosen configurations are slightly optimistic (the test set gives the unbiased estimate).
- TabPFN and TabICL use a 10,000-record context, a fraction of the training set.
- Thresholds maximize F1; a screening application would prefer a lower threshold with higher recall.
- The dataset's origin is undocumented and its labels do not follow clinical criteria.

## Citation

If you use this code, please cite the accompanying course report:

```bibtex
@misc{islam2026diabetes,
  author = {Samiha Islam},
  title  = {Explainable Diabetes Classification: Benchmarking Classical Machine Learning,
            Deep Learning, and Tabular Foundation Models},
  year   = {2026},
  note   = {CISC 5800 Machine Learning course project, Fordham University}
}
```

## Acknowledgements

Dataset by Kaggle user `iammustafatz`. Models built with [scikit-learn](https://scikit-learn.org), [XGBoost](https://xgboost.ai), [LightGBM](https://lightgbm.readthedocs.io), [PyTorch](https://pytorch.org), [TabM](https://github.com/yandex-research/tabm), [TabPFN](https://github.com/PriorLabs/TabPFN), [TabICL](https://github.com/soda-inria/tabicl), and [LIME](https://github.com/marcotcr/lime).
