"""Command line interface: `python -m qalb train|predict ...`."""
import argparse
import json
import sys

from .data import FEATURES
from .model import train
from .predict import predict_patient

HELP = {
    "age": "age in years", "sex": "1 = male, 0 = female",
    "cp": "chest pain type (1-4)", "trestbps": "resting blood pressure (mm Hg)",
    "chol": "serum cholesterol (mg/dl)", "fbs": "fasting blood sugar > 120 (1/0)",
    "restecg": "resting ECG result (0-2)", "thalach": "max heart rate achieved",
    "exang": "exercise-induced angina (1/0)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "slope of peak exercise ST segment (1-3)",
    "ca": "major vessels coloured by fluoroscopy (0-3)",
    "thal": "thalassemia code (3, 6 or 7)",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="qalb", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="download data, train, calibrate, write reports")
    predict_parser = sub.add_parser("predict", help="score one patient")
    for name in FEATURES:
        predict_parser.add_argument(f"--{name}", type=float, required=True, help=HELP[name])
    args = parser.parse_args(argv)

    if args.command == "train":
        print(json.dumps(train(), indent=2))
        return 0
    values = {name: getattr(args, name) for name in FEATURES}
    try:
        result = predict_patient(values)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    print("Note: educational model only -- not medical advice or a diagnosis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
