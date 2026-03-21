from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from genai_mini.config import ExperimentConfig
from genai_mini.data import build_generation_examples, load_sst2_splits
from genai_mini.evaluation import evaluate_generation_model
from genai_mini.modeling import get_device, load_adapter_for_inference, load_base_model, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a base model or a saved OFT adapter on SST-2.")
    parser.add_argument("--config", type=str, required=True, help="Config YAML.")
    parser.add_argument("--adapter-path", type=str, default="", help="Optional saved adapter directory.")
    parser.add_argument(
        "--split",
        type=str,
        choices=["eval", "test"],
        default="test",
        help="Dataset split to evaluate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    tokenizer = load_tokenizer(config.model.name_or_path, trust_remote_code=config.model.trust_remote_code)
    splits = load_sst2_splits(config.data)
    examples = build_generation_examples(splits[args.split], tokenizer, config.data, config.model)

    if args.adapter_path:
        model = load_adapter_for_inference(
            config.model.name_or_path,
            args.adapter_path,
            trust_remote_code=config.model.trust_remote_code,
        )
    else:
        model = load_base_model(config.model.name_or_path, trust_remote_code=config.model.trust_remote_code)

    model.to(get_device())
    metrics, samples = evaluate_generation_model(model, tokenizer, examples, config, split_name=args.split)
    print(json.dumps({"metrics": metrics, "samples": samples[:5]}, indent=2))


if __name__ == "__main__":
    main()
