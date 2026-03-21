# OFT Mini Project

This repository implements a low-resource mini project for the assignment:

- Method: Orthogonal Finetuning (OFT) via Hugging Face PEFT
- Model: default is `Qwen/Qwen2.5-0.5B-Instruct`
- Downstream task: SST-2 sentiment classification framed as prompt-based generation

The design is intentionally conservative for limited compute. The default config keeps the trainable parameters small by adapting only `q_proj` and `v_proj`, and it uses a small SST-2 subset so the experiment remains practical on GPU.

## Environment

You asked to use conda inside WSL. The implementation assumes the WSL `work` environment:

```bash
conda create -n mini_proj python=3.10
conda activate mini_proj
pip install -r requirements.txt
```

## Run the experiment

Default run:

```bash
python scripts/run_experiment.py --config configs/qwen2_0_5b_oft_sst2.yaml
```

Evaluate a saved adapter:

```bash
python scripts/evaluate_adapter.py \
  --config configs/qwen2_0_5b_oft_sst2.yaml \
  --adapter-path outputs/qwen2_0_5b_oft_sst2/best_adapter \
  --split test
```

## References

- OFT docs: https://huggingface.co/docs/peft/main/en/conceptual_guides/oft
- PEFT examples: https://github.com/huggingface/peft/tree/main/examples
- Assignment suggestion for low-resource models mentions small Qwen variants, which is why the default config uses a small Qwen family model.
