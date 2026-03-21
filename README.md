# Parameter-Efficient Finetuning Mini Project

This repository implements a low-resource mini project for the assignment:

- Method: Orthogonal Finetuning (OFT) via Hugging Face PEFT
- Model: default is `Qwen/Qwen2.5-0.5B-Instruct`
- Downstream task: SST-2 sentiment classification framed as prompt-based generation
- Goal: compare base-model vs OFT-adapted performance and save training curves plus before/after results

The design is intentionally conservative for limited compute. The default config keeps the trainable parameters small by adapting only `q_proj` and `v_proj`, and it uses a small SST-2 subset so the experiment remains practical on CPU or low-end GPU.

## Why this task

The assignment allows any downstream task. SST-2 is a good low-resource choice because:

- it is easy to implement with a causal LM using prompts
- the labels are simple and easy to compare before/after finetuning
- the final deliverables are straightforward: training loss, accuracy, macro-F1, and qualitative predictions

## Repository layout

```text
configs/                     experiment configs
docs/report_template.md      suggested 3-page report structure
scripts/run_experiment.py    full pipeline: baseline -> OFT finetune -> final eval -> plots
scripts/evaluate_adapter.py  evaluate a base model or saved adapter
scripts/plot_training_curve.py
src/genai_mini/              project source code
outputs/                     run outputs
```

## Environment

You asked to use conda inside WSL. The implementation assumes the WSL `work` environment:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate work
cd /home/xuanxuan_awe/GenAI_mini
python -m pip install -r requirements.txt
```

## Run the experiment

Tiny quick run:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate work
cd /home/xuanxuan_awe/GenAI_mini
python scripts/run_experiment.py --config configs/qwen2_0_5b_oft_sst2_tiny.yaml
```

Default run:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate work
cd /home/xuanxuan_awe/GenAI_mini
python scripts/run_experiment.py --config configs/qwen2_0_5b_oft_sst2.yaml
```

Evaluate a saved adapter:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate work
cd /home/xuanxuan_awe/GenAI_mini
python scripts/evaluate_adapter.py \
  --config configs/qwen2_0_5b_oft_sst2.yaml \
  --adapter-path outputs/qwen2_0_5b_oft_sst2/best_adapter \
  --split test
```

## Output files

Each run writes to its configured output directory:

- `resolved_config.json`
- `parameter_stats.json`
- `baseline_metrics.json`
- `finetuned_metrics.json`
- `baseline_samples.jsonl`
- `finetuned_samples.jsonl`
- `training_history.json`
- `training_curve.png`
- `before_after_metrics.png`
- `best_adapter/`
- `run_summary.json`

## Notes on low-resource usage

- The default model is a Qwen-family model smaller than the assignment examples using larger LLMs.
- The tiny config is for CPU smoke runs.
- If the base model is still too heavy, reduce `max_train_samples` and `max_test_samples` further.
- If you want a larger Qwen model later, change only `model.name_or_path` in the config and keep the OFT code unchanged.
- OFT uses `q_proj` and `v_proj` by default because it is a strong low-cost compromise between simplicity and parameter efficiency.

## References

- OFT docs: https://huggingface.co/docs/peft/main/en/conceptual_guides/oft
- PEFT examples: https://github.com/huggingface/peft/tree/main/examples
- Assignment suggestion for low-resource models mentions small Qwen variants, which is why the default config uses a small Qwen family model.
