"""Training pipeline orchestrator.

Pipeline steps:

  1. For every candidate model in config.model_selection.models, build an
     imblearn Pipeline (resampling + classifier) and hyperparameter-search it
     against your dedicated validation set (via sklearn's PredefinedSplit —
     each candidate trains once on train_path and scores once on val_path;
     no k-fold CV, since a real held-out validation set already exists and
     re-splitting the training set on top of it would be redundant).
  2. Compare every model's best validation score, pick the overall winner.
  3. Refit the winner on the full training set, tune a decision threshold on
     the validation set (not train — avoids threshold overfitting), then
     report final metrics on validation.
  4. Persist the model, the scaler, and full metadata (config used, scores,
     chosen threshold, feature names) as one bundle via joblib so inference
     can never drift out of sync with how the model was trained.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, PredefinedSplit, RandomizedSearchCV

from . import data as data_mod
from . import evaluate as eval_mod
from . import models as models_mod
from . import utils


def _make_predefined_split(n_train: int, n_val: int) -> PredefinedSplit:
    """-1 = row is always used for training only; 0 = row is scored as the
    single validation fold. This makes GridSearchCV/RandomizedSearchCV
    evaluate each hyperparameter combo on your real val set instead of
    re-splitting the training data into k folds."""
    test_fold = np.concatenate([np.full(n_train, -1), np.zeros(n_val)])
    return PredefinedSplit(test_fold)


def _search_model(model_name, model_space_cfg, cfg, X_train, y_train, X_val, y_val, logger):
    pipeline = models_mod.build_pipeline(
        model_name, cfg["resampling"], cfg["project"]["random_state"]
    )

    if model_name == "voting":
        # Voting classifier's estimators are already fixed inside build_pipeline;
        # nothing meaningful to search beyond what LR/RF/XGB already tuned.
        pipeline.fit(X_train, y_train)
        return pipeline, {"note": "voting classifier uses fixed sub-estimators, no search performed"}

    param_grid = model_space_cfg.get(model_name, {})

    # Combine train+val ONLY for the purposes of the PredefinedSplit search
    # iterator — each candidate still trains on the train rows and is scored
    # once on the val rows; nothing ever gets refit on val itself here
    # because we pass refit=False and do the final fit on X_train ourselves.
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.concatenate([y_train, y_val])
    predefined_split = _make_predefined_split(len(X_train), len(X_val))

    search_cls = RandomizedSearchCV if cfg["model_selection"]["search_type"] == "random" else GridSearchCV
    common_kwargs = dict(
        estimator=pipeline,
        scoring=cfg["model_selection"]["scoring"],
        cv=predefined_split,
        n_jobs=cfg["model_selection"]["n_jobs"],
        refit=False,   # we refit manually on X_train only, see below
    )
    if search_cls is RandomizedSearchCV:
        n_iter = min(
            cfg["model_selection"]["n_iter"],
            int(np.prod([len(v) for v in param_grid.values()])) if param_grid else 1,
        )
        search = RandomizedSearchCV(
            param_distributions=param_grid, n_iter=n_iter,
            random_state=cfg["project"]["random_state"], **common_kwargs,
        )
    else:
        search = GridSearchCV(param_grid=param_grid, **common_kwargs)

    logger.info(f"Searching hyperparameters for '{model_name}' against the validation set ({search_cls.__name__})...")
    search.fit(X_combined, y_combined)

    logger.info(f"[{model_name}] best validation {cfg['model_selection']['scoring']}: {search.best_score_:.4f}")
    logger.info(f"[{model_name}] best params: {search.best_params_}")

    # Refit the winning hyperparameters on train only (not train+val) so the
    # validation set stays untouched for threshold tuning and final reporting.
    best_estimator = clone(pipeline).set_params(**search.best_params_)
    best_estimator.fit(X_train, y_train)

    return best_estimator, {
        "val_search_score": float(search.best_score_),
        "best_params": {k: (v if not hasattr(v, "item") else v.item()) for k, v in search.best_params_.items()},
    }


def run_training(config_path: str, model_space_path: str) -> dict:
    cfg = utils.load_yaml(config_path)
    model_space_cfg = utils.load_yaml(model_space_path)

    utils.set_seed(cfg["project"]["random_state"])
    logger = utils.get_logger(
        "train",
        log_dir=cfg["artifacts"]["logs_dir"] if cfg["logging"]["log_to_file"] else None,
        level=cfg["logging"]["level"],
    )

    d = cfg["data"]
    logger.info(f"Loading training data from {d['train_path']}")
    train_df, X_train_raw, y_train = data_mod.load_data(
        d["train_path"], d["target_col"], d["amount_col"], d["time_col"],
        d["drop_cols"], d["log_transform_amount"], d["engineer_time_features"],
    )
    logger.info(f"Loading validation data from {d['val_path']}")
    val_df, X_val_raw, y_val = data_mod.load_data(
        d["val_path"], d["target_col"], d["amount_col"], d["time_col"],
        d["drop_cols"], d["log_transform_amount"], d["engineer_time_features"],
    )

    logger.info(f"Train class balance: {data_mod.class_counts(y_train)}")
    logger.info(f"Val class balance:   {data_mod.class_counts(y_val)}")

    X_train, scaler = data_mod.scale_data(X_train_raw)
    X_val, _ = data_mod.scale_data(X_val_raw, scaler)

    results = {}
    fitted = {}
    for model_name in cfg["model_selection"]["models"]:
        try:
            model, meta = _search_model(model_name, model_space_cfg, cfg, X_train, y_train, X_val, y_val, logger)
        except ImportError as e:
            logger.warning(f"Skipping '{model_name}': {e}")
            continue
        fitted[model_name] = model
        results[model_name] = meta

        if cfg["artifacts"]["save_all_candidates"]:
            val_scores = model.predict_proba(X_val)[:, 1]
            candidate_meta = {**meta, "val_pr_auc": eval_mod.pr_auc_score(y_val, val_scores)}
            utils.save_artifact_bundle(cfg["artifacts"]["models_dir"], model, scaler, candidate_meta, tag=model_name)

    # ---- pick overall winner by validation PR-AUC (not train CV score, to
    #      avoid picking a model that just overfit its own resampled folds) ----
    best_name, best_val_pr_auc, best_val_scores = None, -1.0, None
    for name, model in fitted.items():
        val_scores = model.predict_proba(X_val)[:, 1]
        val_pr_auc = eval_mod.pr_auc_score(y_val, val_scores)
        logger.info(f"[{name}] validation PR-AUC: {val_pr_auc:.4f}")
        if val_pr_auc > best_val_pr_auc:
            best_name, best_val_pr_auc, best_val_scores = name, val_pr_auc, val_scores

    if best_name is None:
        raise RuntimeError("No model was successfully trained — check config.model_selection.models")

    best_model = fitted[best_name]
    logger.info(f"Best model: {best_name} (validation PR-AUC = {best_val_pr_auc:.4f})")

    # ---- decision-threshold search: convert predict_proba scores into a
    #      fraud/not-fraud label using a threshold tuned on the validation
    #      set's precision-recall curve, per config.threshold_tuning ----
    threshold = 0.5
    threshold_stats = {}
    if cfg["threshold_tuning"]["enabled"]:
        logger.info(
            f"Searching for best decision threshold on the validation set "
            f"(optimize_for={cfg['threshold_tuning']['optimize_for']})..."
        )
        threshold, threshold_stats = eval_mod.find_best_threshold(
            y_val, best_val_scores,
            optimize_for=cfg["threshold_tuning"]["optimize_for"],
            min_recall=cfg["threshold_tuning"]["min_recall"],
        )
        logger.info(f"Tuned decision threshold: {threshold:.4f} | stats: {threshold_stats}")
    else:
        logger.info("Threshold tuning disabled in config — using default 0.5 threshold.")

    final_eval = eval_mod.evaluate_at_threshold(y_val, best_val_scores, threshold)
    logger.info("Final validation report:\n" + final_eval["report"])

    metadata = {
        "model_name": best_name,
        "feature_names": list(train_df.columns),
        "threshold": threshold,
        "threshold_stats": threshold_stats,
        "val_pr_auc": best_val_pr_auc,
        "val_metrics": {k: v for k, v in final_eval.items() if k != "report"},
        "cv_metadata": results.get(best_name, {}),
        "config_used": cfg,
    }
    bundle_path = utils.save_artifact_bundle(
        cfg["artifacts"]["models_dir"], best_model, scaler, metadata, tag="best_model"
    )
    logger.info(f"Saved best model bundle to {bundle_path}")

    report_path = Path(cfg["artifacts"]["reports_dir"]) / f"training_report_{utils.timestamp()}.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(f"Best model: {best_name}\n")
        f.write(f"Validation PR-AUC: {best_val_pr_auc:.4f}\n")
        f.write(f"Decision threshold: {threshold:.4f}\n\n")
        f.write(final_eval["report"])
    logger.info(f"Saved training report to {report_path}")

    return {"bundle_path": str(bundle_path), "report_path": str(report_path), **metadata}


if __name__ == "__main__":
    run_training("config/config.yaml", "config/model_space.yaml")
