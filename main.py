"""CLI entrypoint.

Usage:
    python main.py train --config config/config.yaml --model-space config/model_space.yaml
    python main.py test  --config config/config.yaml --bundle artifacts/models/best_model_latest.joblib
"""
from __future__ import annotations

import argparse

from src.predict import evaluate_on_test
from src.train import run_training


def main():
    parser = argparse.ArgumentParser(description="Credit card fraud detection pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and select the best model")
    p_train.add_argument("--config", default="config/config.yaml")
    p_train.add_argument("--model-space", default="config/model_space.yaml")

    p_test = sub.add_parser("test", help="Evaluate a saved model bundle on the held-out test set")
    p_test.add_argument("--config", default="config/config.yaml")
    p_test.add_argument("--bundle", default="artifacts/models/best_model_latest.joblib")

    args = parser.parse_args()

    if args.command == "train":
        run_training(args.config, args.model_space)
    elif args.command == "test":
        evaluate_on_test(args.config, args.bundle)


if __name__ == "__main__":
    main()
