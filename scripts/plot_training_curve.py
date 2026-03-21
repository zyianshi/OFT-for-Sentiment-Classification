from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from genai_mini.plotting import plot_before_after_metrics, plot_training_history
from genai_mini.utils import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild experiment plots from JSON files.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory with saved JSON metrics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    history = load_json(output_dir / "training_history.json")
    baseline_metrics = load_json(output_dir / "baseline_metrics.json")
    finetuned_metrics = load_json(output_dir / "finetuned_metrics.json")

    plot_training_history(history, output_dir / "training_curve.png")
    plot_before_after_metrics(baseline_metrics, finetuned_metrics, output_dir / "before_after_metrics.png")
    print(f"Plots updated under {output_dir}")


if __name__ == "__main__":
    main()
