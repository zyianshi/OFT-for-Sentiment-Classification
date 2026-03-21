# Mini-Project Report Template

Use this as a starting structure for the required 3-page report.

## 1. Task and setup

- Briefly state the assignment goal: OFT finetuning for a pretrained foundation model.
- State the chosen model and explain the low-resource constraint.
- State the downstream task: SST-2 sentiment classification with prompt-based generation.
- Mention the dataset split strategy used in this repo:
  - train subset from SST-2 train split
  - eval subset held out from the train split
  - final test on SST-2 validation split

## 2. Method

- Base model: `Qwen/Qwen2.5-0.5B-Instruct` or the model you finally used
- PEFT method: OFT
- Target modules: `q_proj`, `v_proj`
- Important hyperparameters:
  - `oft_block_size`
  - learning rate
  - epochs
  - train/eval/test subset sizes

## 3. Results

Include:

- training loss curve (`training_curve.png`)
- before/after quantitative comparison (`before_after_metrics.png`)
- test accuracy before OFT
- test accuracy after OFT
- macro-F1 before OFT
- macro-F1 after OFT

## 4. Qualitative examples

Pick several rows from:

- `baseline_samples.jsonl`
- `finetuned_samples.jsonl`

Show cases where OFT fixed a wrong prediction, and cases where it still fails.

## 5. Findings

Useful discussion points:

- Whether OFT improved label consistency on a small dataset
- How much performance changed under strict resource limits
- Why prompt-based classification is a good fit for a causal LM
- What you would change with more GPU memory or more training time
