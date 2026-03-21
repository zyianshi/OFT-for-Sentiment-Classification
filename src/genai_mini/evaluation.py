from __future__ import annotations

from typing import Any

import torch
from tqdm.auto import tqdm

from genai_mini.prompts import VALID_LABELS, extract_label_from_generation
from genai_mini.utils import chunked


def _compute_macro_f1(predictions: list[str], gold_labels: list[str]) -> float:
    label_scores: list[float] = []
    for label in VALID_LABELS:
        true_positive = sum(pred == label and gold == label for pred, gold in zip(predictions, gold_labels))
        false_positive = sum(pred == label and gold != label for pred, gold in zip(predictions, gold_labels))
        false_negative = sum(pred != label and gold == label for pred, gold in zip(predictions, gold_labels))

        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        if precision + recall == 0:
            label_scores.append(0.0)
        else:
            label_scores.append(2 * precision * recall / (precision + recall))
    return sum(label_scores) / len(label_scores)


def evaluate_generation_model(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    config: Any,
    split_name: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    device = next(model.parameters()).device
    model.eval()

    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    predictions: list[str] = []
    references: list[str] = []
    samples: list[dict[str, Any]] = []

    progress = tqdm(
        chunked(examples, config.training.per_device_eval_batch_size),
        total=(len(examples) + config.training.per_device_eval_batch_size - 1)
        // config.training.per_device_eval_batch_size,
        desc=f"Evaluating {split_name}",
        leave=False,
    )

    prompt_max_length = max(8, config.model.max_seq_length - config.generation.max_new_tokens)

    with torch.inference_mode():
        for batch in progress:
            prompts = [row["prompt"] for row in batch]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=prompt_max_length,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            prompt_length = encoded["input_ids"].shape[1]

            generated = model.generate(
                **encoded,
                max_new_tokens=config.generation.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            continuations = generated[:, prompt_length:]
            decoded = tokenizer.batch_decode(continuations, skip_special_tokens=True)

            for row, generation in zip(batch, decoded):
                prediction = extract_label_from_generation(generation)
                predictions.append(prediction)
                references.append(row["label_text"])

                if len(samples) < 20:
                    samples.append(
                        {
                            "sentence": row["sentence"],
                            "gold_label": row["label_text"],
                            "predicted_label": prediction,
                            "raw_generation": generation.strip(),
                        }
                    )

    tokenizer.padding_side = original_padding_side

    correct = sum(pred == gold for pred, gold in zip(predictions, references))
    unknown = sum(pred == "unknown" for pred in predictions)
    accuracy = correct / len(references) if references else 0.0
    macro_f1 = _compute_macro_f1(predictions, references) if references else 0.0

    metrics = {
        "split_size": float(len(references)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "unknown_predictions": float(unknown),
    }
    return metrics, samples
