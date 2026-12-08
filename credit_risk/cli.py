"""Command-line interface: ``python -m credit_risk.cli train|score``."""
from __future__ import annotations

import argparse
import sys

from .exceptions import CreditRiskError
from .loaders import LoaderFactory
from .logging_config import setup_logging
from .pipeline import CreditRiskPipeline
from .reporting import ReportGenerator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="credit_risk", description="Credit risk prediction tool")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train, calibrate, evaluate and save models")
    train.add_argument("--data", required=True, help="CSV/XLS(X) file with borrower data and the default label")
    train.add_argument("--output", default="models/credit_risk_pipeline.joblib")
    train.add_argument("--tune", action="store_true", help="run a small random hyperparameter search")
    train.add_argument("--calibration", choices=["isotonic", "platt"], default="isotonic")

    score = sub.add_parser("score", help="batch-score borrowers with a saved model")
    score.add_argument("--model", default="models/credit_risk_pipeline.joblib")
    score.add_argument("--input", required=True)
    score.add_argument("--output", default="scores.csv")
    score.add_argument("--pdf", help="optional path for a PDF summary report")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    try:
        if args.command == "train":
            pipe = CreditRiskPipeline(calibration_method=args.calibration, tune=args.tune)
            res = pipe.run_from_file(args.data)
            print(res.validation.summary())
            print(res.comparison.to_string(index=False))
            print(f"Best model (validation PR-AUC): {res.best_model} | thresholds t1={res.t1:.2f}, t2={res.t2:.2f}")
            print(f"Saved to {pipe.save(args.output)}")
        else:
            pipe = CreditRiskPipeline.load(args.model)
            scores = pipe.score(LoaderFactory.load(args.input))
            with open(args.output, "wb") as fh:
                fh.write(ReportGenerator.scores_csv(scores))
            print(f"Scored {len(scores)} borrowers -> {args.output}")
            if pipe.last_validation and pipe.last_validation.n_rejected:
                print(pipe.last_validation.summary())
            if args.pdf:
                pdf = ReportGenerator().summary_pdf(scores, pipe.best_model_name, pipe.classifier.t1, pipe.classifier.t2)
                with open(args.pdf, "wb") as fh:
                    fh.write(pdf)
                print(f"PDF report -> {args.pdf}")
    except CreditRiskError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
