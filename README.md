# Credit Card Fraud Detection

A configuration-driven pipeline for training and evaluating fraud detection
models on imbalanced credit card transaction data.

## Features

- **Config-driven.** All paths, hyperparameter ranges, resampling settings,
  candidate models, and threshold policy live in `config/*.yaml` — nothing
  is hardcoded in `src/`.
- **Leakage-safe resampling.** SMOTE / undersampling runs as a step inside an
  `imblearn` Pipeline, refit on each cross-validation fold rather than once
  on the full training set, so synthetic or resampled rows never leak
  information into a held-out fold.
- **Proper model selection.** Each candidate model is hyperparameter-searched
  with `RandomizedSearchCV` / `GridSearchCV` against a dedicated validation
  set (via `PredefinedSplit`), and models are compared on PR-AUC
  (`average_precision`), the appropriate metric for heavy class imbalance.
- **Tuned decision threshold.** Rather than the classifier's default 0.5
  cutoff, the precision-recall curve on the validation set is scanned for a
  threshold that maximizes F1/F2 or meets a minimum-recall target.
- **Cyclical time features.** The raw `Time` column (seconds since the first
  transaction) is converted into hour-of-day `sin`/`cos` features, which
  better capture time-of-day fraud patterns.
- **Reproducible artifacts.** Model, scaler, decision threshold, and full
  training metadata are persisted together in a single `joblib` bundle, so
  evaluation can never drift out of sync with how the model was trained.

## Results

Best model: **`random_forest`** (selected on validation PR-AUC)

| Metric              | Validation | Held-out test |
|----------------------|-----------|---------------|
| PR-AUC                | 0.8524    | 0.8355        |
| Decision threshold     | 0.6864    | 0.6864        |

Per-class metrics (fraud = positive class, threshold = 0.6864):

**Validation set**

| Class          | Precision | Recall | F1-score | Support |
|-----------------|-----------|--------|----------|---------|
| 0 (legitimate)  | 0.9997    | 0.9998 | 0.9998   | 56,870  |
| 1 (fraud)       | 0.8810    | 0.8222 | 0.8506   | 90      |
| **Accuracy**    |           |        | 0.9995   | 56,960  |

**Held-out test set**

| Class          | Precision | Recall | F1-score | Support |
|-----------------|-----------|--------|----------|---------|
| 0 (legitimate)  | 0.9998    | 0.9997 | 0.9997   | 56,863  |
| 1 (fraud)       | 0.8333    | 0.8763 | 0.8543   | 97      |
| **Accuracy**    |           |        | 0.9995   | 56,960  |

The model holds up well going from validation to the held-out test set: PR-AUC
only drops ~0.017, and fraud-class F1 is actually slightly higher on test
(0.8543 vs. 0.8506), driven by better recall (0.876 vs. 0.822) at a small cost
in precision — i.e. it catches a bit more fraud at the price of a few more
false positives, which is a reasonable trade-off for this use case.

> Full run report: [`artifacts/reports/training_report_20260806_101140.txt`](artifacts/reports/training_report_20260806_101140.txt)

## Layout

```
config/
  config.yaml          # paths, resampling, model list, threshold policy
  model_space.yaml      # hyperparameter search ranges per model
src/
  data.py               # loading, feature engineering, scaling
  models.py             # model + resampling registry -> imblearn Pipeline
  evaluate.py            # metrics + decision-threshold tuning
  train.py               # hyperparameter search, model selection, persistence
  predict.py             # held-out test set evaluation
  utils.py               # config/logging/artifact helpers
artifacts/
  models/               # saved model+scaler+metadata bundles (joblib)
  reports/              # human-readable training reports
  logs/                 # run logs
main.py                  # CLI: train / test
```

## Usage

```bash
pip install -r requirements.txt

# point config/config.yaml -> data.train_path/val_path/test_path at your CSVs, then:
python main.py train
python main.py test --bundle artifacts/models/best_model_latest.joblib
```

## Suggested next steps

- Try the `SMOTEENN`/`ADASYN` resampling variants already stubbed in `models.py`.
- Add cost-sensitive evaluation (assign a $ cost to false negatives vs. false
  positives) instead of a pure F-score — usually more meaningful for fraud.
- Swap `RandomizedSearchCV` for Optuna/Bayesian search for a smarter
  hyperparameter search than random sampling.
- Add SHAP-based feature importance/explainability reporting for the winning
  model, useful for a fraud analyst reviewing flagged transactions.
- Consider an isolation-forest or autoencoder anomaly-detection model as an
  additional ensemble member — unsupervised methods sometimes catch fraud
  patterns that don't resemble anything in the labeled training data.
