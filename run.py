"""Command line. Run a case, or continue one that stopped:

    python run.py --spec cases/grokking/spec.yaml
    python run.py --spec cases/grokking/spec.yaml --out runs/short gpu_hours=0.5 'gpus=[0]'
"""
import argparse
import json
from pathlib import Path

from autodiscovery.pipeline import run_pipeline


def parse_change(text):
    """gpu_hours=0.5 -> ("gpu_hours", 0.5)"""
    key, value = text.split("=", 1)
    return key, json.loads(value)


def main():
    parser = argparse.ArgumentParser(description="Run a case. The same command continues a run that stopped.")
    parser.add_argument("--spec", type=Path, required=True, help="the case's spec.yaml")
    parser.add_argument("--out", type=Path, help="run folder (default: runs/<case>)")
    parser.add_argument("changes", nargs="*", type=parse_change, metavar="key=value", help="change a top-level setting of the spec")
    args = parser.parse_args()

    spec_file = args.spec.resolve()
    out = args.out or Path(__file__).parent / "runs" / spec_file.parent.name
    run_pipeline(spec_file, out.resolve(), dict(args.changes))


if __name__ == "__main__":
    main()
