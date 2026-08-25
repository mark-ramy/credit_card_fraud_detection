"""Held-out test set evaluation.

Loads the model, scaler, and decision threshold saved by train.py as a single
bundle, guaranteeing that evaluation uses the exact preprocessing and
threshold the model was trained with.
"""
from __future__ import annotations

from . import data as data_mod
from . import evaluate as eval_mod
from . import utils


def evaluate_on_test(config_path: str, bundle_path: str) -> dict:
    """Evaluate a saved model bundle on the held-out test set."""
    cfg = utils.load_yaml(config_path)
    logger = utils.get_logger("predict", level=cfg["logging"]["level"])

    bundle = utils.load_artifact_bundle(bundle_path)
    model, scaler, metadata = bundle["model"], bundle["scaler"], bundle["metadata"]

    d = cfg["data"]
    _, X_test_raw, y_test = data_mod.load_data(
        d["test_path"], d["target_col"], d["amount_col"], d["time_col"],
        d["drop_cols"], d["log_transform_amount"], d["engineer_time_features"],
    )
    X_test, _ = data_mod.scale_data(X_test_raw, scaler)

    y_scores = model.predict_proba(X_test)[:, 1]
    threshold = metadata["threshold"]

    result = eval_mod.evaluate_at_threshold(y_test, y_scores, threshold)
    logger.info(f"Test PR-AUC: {result['pr_auc']:.4f} | threshold: {threshold:.4f}")
    logger.info("Test report:\n" + result["report"])
    return result


if __name__ == "__main__":
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/config.yaml"
    bundle_path = sys.argv[2] if len(sys.argv) > 2 else "artifacts/models/best_model_latest.joblib"
    evaluate_on_test(config_path, bundle_path)
