"""Model and resampling registry.

Resampling (SMOTE / undersampling) is implemented as a step inside an
imblearn Pipeline rather than applied once to the whole training set up
front. Fitting the resampler within the pipeline ensures it is refit on each
cross-validation fold, so synthetic or undersampled rows generated from the
training fold never leak information into that fold's held-out validation
rows. This keeps validation scores honest and lets RandomizedSearchCV /
GridSearchCV tune resampling and model hyperparameters jointly.
"""
from __future__ import annotations

from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


def _build_resampler(resampling_cfg: dict, random_state: int):
    method = resampling_cfg.get("method", "none")

    if method == "none":
        return None
    if method == "smote":
        return SMOTE(
            sampling_strategy=resampling_cfg.get("sampling_strategy_minority", 0.1),
            k_neighbors=resampling_cfg.get("smote_k_neighbors", 5),
            random_state=random_state,
        )
    if method == "random_under":
        return RandomUnderSampler(
            sampling_strategy=resampling_cfg.get("sampling_strategy_majority", 0.5),
            random_state=random_state,
        )
    if method == "smote_undersample":
        # Returned as a list of (name, step) tuples rather than a nested Pipeline —
        # imblearn/sklearn Pipelines don't allow a Pipeline as an intermediate step,
        # so these get spliced directly into the outer pipeline's steps instead.
        over = SMOTE(
            sampling_strategy=resampling_cfg.get("sampling_strategy_minority", 0.1),
            k_neighbors=resampling_cfg.get("smote_k_neighbors", 5),
            random_state=random_state,
        )
        under = RandomUnderSampler(
            sampling_strategy=resampling_cfg.get("sampling_strategy_majority", 0.5),
            random_state=random_state,
        )
        return [("over", over), ("under", under)]
    if method == "smoteenn":
        return SMOTEENN(random_state=random_state)

    raise ValueError(f"Unknown resampling method: {method}")


def build_pipeline(model_name: str, resampling_cfg: dict, random_state: int) -> ImbPipeline:
    """Return an imblearn Pipeline of [resampler? -> classifier] for a given model name."""
    resampler = _build_resampler(resampling_cfg, random_state)

    if model_name == "logistic_regression":
        clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2,
            class_weight="balanced", random_state=random_state, n_jobs=-1,
        )
    elif model_name == "xgboost":
        if not _HAS_XGB:
            raise ImportError("xgboost is not installed. `pip install xgboost` or remove it from config.model_selection.models")
        clf = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="aucpr", random_state=random_state, n_jobs=-1,
        )
    elif model_name == "voting":
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2,
            class_weight="balanced", random_state=random_state, n_jobs=-1,
        )
        estimators = [("lr", lr), ("rf", rf)]
        if _HAS_XGB:
            estimators.append(("xgb", XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                eval_metric="aucpr", random_state=random_state, n_jobs=-1,
            )))
        clf = VotingClassifier(estimators=estimators, voting="soft")
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    steps = []
    if resampler is not None:
        if isinstance(resampler, list):  # e.g. smote_undersample: multiple chained steps
            steps.extend(resampler)
        else:
            steps.append(("resample", resampler))
    steps.append(("clf", clf))

    return ImbPipeline(steps=steps)


AVAILABLE_MODELS = ["logistic_regression", "random_forest", "xgboost", "voting"]
