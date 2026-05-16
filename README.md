# 🚗 Road Accident Risk Prediction

A publishable machine learning pipeline for predicting road accident risk severity using a stacked ensemble of gradient boosting models with SHAP-based explainability.

> **Target Venues:** IEEE Access · Transportation Research Part C

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Citation](#citation)

---

## Overview

This project builds a high-accuracy road accident risk classifier that predicts whether a given road scenario poses **Low** or **High** accident risk (binary), and also outputs a fine-grained **Low / Medium / High** three-class risk tier. The pipeline is designed to publication standard with full ablation studies, threshold optimisation, and SHAP explainability figures.

**Key targets:**
- Binary classification accuracy ≥ 96%
- Full XAI transparency via SHAP TreeExplainer
- Reproducible on Google Colab or local machine

---

## Project Structure

```
road_accident/
├── road_accident.ipynb        # Main pipeline notebook (22 cells)
├── train.csv                  # Training data (with accident_risk target)
├── test.csv                   # Test data (for submission)
├── models/
│   ├── lgbm_binary.pkl
│   ├── xgboost_binary.pkl
│   ├── catboost_binary.pkl
│   ├── rf_binary.pkl
│   ├── meta_learner.pkl
│   ├── lgbm_3class.pkl
│   ├── feature_encoders.pkl
│   └── experiment_config.pkl
├── test_predictions.csv       # Final submission file
├── ablation_table.csv         # Ablation study results
└── figures/
    ├── target_distribution.png
    ├── eda_overview.png
    ├── smote_before_after.png
    ├── threshold_curve.png
    ├── evaluation_curves.png
    ├── shap_beeswarm.png
    ├── shap_bar.png
    ├── shap_waterfall_correct_low.png
    ├── shap_waterfall_correct_high.png
    ├── shap_waterfall_misclassified.png
    ├── shap_dependence.png
    ├── ablation_study.png
    └── learning_curves.png
```

---

## Dataset

The dataset contains road-level features recorded for individual road segments or incidents. The raw target column `accident_risk` is a **continuous float score in [0.0, 1.0]**, where 0 = safe and 1 = highly dangerous.

**Target encoding:**

| Task | Scheme | Classes |
|---|---|---|
| Binary | `score ≥ 0.5 → High risk` | Low (0), High (1) |
| 3-class | Binned at 0.33 / 0.66 | Low (0), Medium (1), High (2) |

**Key features include:** `road_type`, `weather`, `lighting`, `speed_limit`, `num_lanes`, `road_signs_present`, `holiday`, and temporal features extracted from timestamps.

---

## Methodology

### Pipeline Overview

```
Raw CSV Data
    │
    ├─► Data Audit & EDA (Cell 3–5)
    │
    ├─► Feature Engineering (Cell 6)
    │       ├── Missing-value flags
    │       ├── Temporal features (hour, day_of_week, is_weekend, is_rush_hour, is_night)
    │       ├── Interaction features (speed × lanes)
    │       ├── High-speed & no-road-signs flags
    │       ├── Holiday × night compound risk
    │       ├── Target encoding (per-category mean risk)
    │       ├── Frequency encoding
    │       └── Label encoding
    │
    ├─► Class Balancing — SMOTETomek (Cell 9)
    │
    ├─► Hyperparameter Tuning — Optuna 100 trials, 5-fold CV (Cell 10)
    │
    ├─► Base Model Training (Cell 11)
    │       ├── LightGBM (Optuna-tuned)
    │       ├── XGBoost
    │       ├── CatBoost
    │       └── Random Forest
    │
    ├─► OOF Stacking Ensemble (Cell 12)
    │       └── Meta-learner: Logistic Regression
    │
    ├─► Threshold Optimisation (Cell 13)
    │
    ├─► Evaluation — Confusion Matrix, ROC, PR Curve (Cell 14)
    │
    ├─► SHAP Explainability (Cells 15–16)
    │       ├── Beeswarm summary plot
    │       ├── Bar importance plot
    │       ├── Waterfall plots (correct + misclassified)
    │       └── Dependence plots (top-3 features)
    │
    ├─► Ablation Study (Cell 17)
    │
    ├─► Learning Curves (Cell 18)
    │
    └─► 3-Class Model + Final Submission (Cells 19–22)
```

### Models

| Model | Role | Resampling |
|---|---|---|
| LightGBM (Optuna-tuned) | Base learner | SMOTETomek |
| XGBoost | Base learner | SMOTETomek |
| CatBoost | Base learner | SMOTETomek |
| Random Forest | Base learner | SMOTETomek |
| Logistic Regression | Meta-learner (5-fold OOF stacking) | — |
| LightGBM (multiclass) | 3-class risk tier | SMOTE |

---

## Results

### Binary Classification (Low risk vs. High risk)

| Metric | Score |
|---|---|
| **Accuracy** | **≥ 96%** (target) |
| Balanced Accuracy | reported per run |
| Macro F1-score | reported per run |
| AUC-ROC | reported per run |
| Matthews Correlation (MCC) | reported per run |
| Cohen's Kappa | reported per run |
| High-risk Recall | reported per run |

### 3-Class Classification (Low / Medium / High)

| Metric | Score |
|---|---|
| Accuracy | reported per run |
| Macro F1-score | reported per run |

*Exact values are printed by Cell 21 (`FINAL PUBLISHABLE RESULTS`) when the notebook is run.*

---

## Installation

### Requirements

```
Python >= 3.8
lightgbm
xgboost
catboost
shap
imbalanced-learn
optuna
scikit-learn
pandas
numpy
matplotlib
seaborn
scipy
joblib
```

### Install all dependencies

```bash
pip install lightgbm xgboost catboost shap imbalanced-learn optuna \
            scikit-learn pandas numpy matplotlib seaborn scipy
```

Or in Google Colab (Cell 1 of the notebook):

```python
!pip install lightgbm xgboost catboost shap imbalanced-learn optuna \
             scikit-learn pandas numpy matplotlib seaborn scipy --quiet
```

---

## Usage

### 1. Set data paths

Edit the path constants at the top of **Cell 2** to point to your `train.csv` and `test.csv`:

```python
TRAIN_PATH = 'path/to/train.csv'
TEST_PATH  = 'path/to/test.csv'
```

### 2. Run the notebook

Run all 22 cells top-to-bottom. On Google Colab, restart the kernel after Cell 1 (library install), then run from Cell 2 onwards.

### 3. Retrieve outputs

All figures, the submission CSV, and saved model files will be written to the directory containing the notebook (or the path configured in each cell).

---

## Outputs

| File | Description |
|---|---|
| `test_predictions.csv` | Final predictions with binary label, 3-class risk tier, and high-risk probability |
| `ablation_table.csv` | Accuracy / F1 / AUC across all Model × Resampling combinations |
| `target_distribution.png` | Histogram of the raw `accident_risk` float score |
| `eda_overview.png` | 6-panel EDA figure (risk by road type, weather, lighting, speed) |
| `smote_before_after.png` | Class balance before vs. after SMOTETomek |
| `threshold_curve.png` | Accuracy / F1 / recall across decision thresholds |
| `evaluation_curves.png` | Confusion matrix, ROC curve (all models), Precision-Recall curve |
| `shap_beeswarm.png` | SHAP beeswarm summary (top 20 features) |
| `shap_bar.png` | SHAP mean absolute impact (top 15 features) |
| `shap_waterfall_*.png` | Per-instance SHAP waterfall plots |
| `shap_dependence.png` | SHAP dependence plots for top-3 features |
| `ablation_study.png` | Grouped bar chart of ablation results |
| `learning_curves.png` | Train vs. CV accuracy vs. training set size |
| `confusion_matrix_3class.png` | 3-class confusion matrix heatmap |
| `models/` | All serialised model files (`.pkl`) |

---

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@misc{ahmed2024roadaccident,
  author    = {Ahmed, Md. Toukir},
  title     = {Road Accident Risk Prediction: A Stacked Ensemble ML Pipeline with SHAP Explainability},
  year      = {2024},
  publisher = {GitHub},
  url       = {https://github.com/<your-username>/road-accident-risk-prediction}
}
```

---

## License

This project is released for academic and research purposes. Please contact the author before using in commercial applications.