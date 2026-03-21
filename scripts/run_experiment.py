from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from genai_mini.pipeline import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full OFT SST-2 experiment.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/qwen2_0_5b_oft_sst2.yaml",
        help="Path to the YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_experiment(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
