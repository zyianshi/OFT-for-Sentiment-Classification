from __future__ import annotations

from pathlib import Path

from genai_mini.config import ExperimentConfig
from genai_mini.data import build_generation_examples, load_sst2_splits, prepare_training_dataset
from genai_mini.evaluation import evaluate_generation_model
from genai_mini.modeling import build_oft_model, get_device, load_adapter_for_inference, load_base_model, load_tokenizer
from genai_mini.plotting import plot_before_after_metrics, plot_training_history
from genai_mini.training import train_oft_model
from genai_mini.utils import count_parameters, ensure_dir, save_json, save_jsonl, set_seed


def run_experiment(config_path: str | Path) -> dict[str, object]:
    config = ExperimentConfig.from_yaml(config_path)
    output_dir = ensure_dir(config.training.output_dir)
    save_json(output_dir / "resolved_config.json", config.to_dict())
    set_seed(config.data.seed)

    tokenizer = load_tokenizer(
        config.model.name_or_path,
        trust_remote_code=config.model.trust_remote_code,
    )
    raw_splits = load_sst2_splits(config.data)
    train_dataset = prepare_training_dataset(raw_splits["train"], tokenizer, config.data, config.model)
    eval_examples = build_generation_examples(raw_splits["eval"], tokenizer, config.data, config.model)
    test_examples = build_generation_examples(raw_splits["test"], tokenizer, config.data, config.model)

    base_model = load_base_model(
        config.model.name_or_path,
        trust_remote_code=config.model.trust_remote_code,
    )
    base_model.to(get_device())
    baseline_metrics, baseline_samples = evaluate_generation_model(
        model=base_model,
        tokenizer=tokenizer,
        examples=test_examples,
        config=config,
        split_name="test-base",
    )
    save_json(output_dir / "baseline_metrics.json", baseline_metrics)
    save_jsonl(output_dir / "baseline_samples.jsonl", baseline_samples)

    train_model = load_base_model(
        config.model.name_or_path,
        trust_remote_code=config.model.trust_remote_code,
    )
    oft_model, target_modules = build_oft_model(train_model, config)
    parameter_stats = count_parameters(oft_model)
    parameter_stats["target_modules"] = target_modules
    save_json(output_dir / "parameter_stats.json", parameter_stats)

    train_result = train_oft_model(
        model=oft_model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_examples=eval_examples,
        config=config,
        output_dir=output_dir,
    )

    adapted_model = load_adapter_for_inference(
        model_name_or_path=config.model.name_or_path,
        adapter_path=str(train_result.best_adapter_dir),
        trust_remote_code=config.model.trust_remote_code,
    )
    adapted_model.to(get_device())
    finetuned_metrics, finetuned_samples = evaluate_generation_model(
        model=adapted_model,
        tokenizer=tokenizer,
        examples=test_examples,
        config=config,
        split_name="test-oft",
    )
    save_json(output_dir / "finetuned_metrics.json", finetuned_metrics)
    save_jsonl(output_dir / "finetuned_samples.jsonl", finetuned_samples)

    plot_training_history(train_result.history, output_dir / "training_curve.png")
    plot_before_after_metrics(baseline_metrics, finetuned_metrics, output_dir / "before_after_metrics.png")

    summary = {
        "experiment_name": config.experiment_name,
        "output_dir": str(output_dir),
        "device": str(get_device()),
        "baseline_metrics": baseline_metrics,
        "best_eval_metrics": train_result.best_eval_metrics,
        "finetuned_metrics": finetuned_metrics,
        "parameter_stats": parameter_stats,
    }
    save_json(output_dir / "run_summary.json", summary)
    return summary
