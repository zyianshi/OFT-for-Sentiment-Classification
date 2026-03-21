from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from genai_mini.evaluation import evaluate_generation_model
from genai_mini.utils import save_json


@dataclass
class TrainResult:
    history: list[dict[str, float]]
    best_eval_metrics: dict[str, float]
    best_adapter_dir: Path


class CausalLMCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        padded_inputs = self.tokenizer.pad(
            [{"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]} for item in features],
            return_tensors="pt",
        )

        max_length = padded_inputs["input_ids"].shape[1]
        labels = []
        for item in features:
            pad_length = max_length - len(item["labels"])
            labels.append(item["labels"] + [-100] * pad_length)

        padded_inputs["labels"] = torch.tensor(labels, dtype=torch.long)
        return padded_inputs


def train_oft_model(
    model: torch.nn.Module,
    tokenizer: Any,
    train_dataset: Any,
    eval_examples: list[dict[str, Any]],
    config: Any,
    output_dir: Path,
) -> TrainResult:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.per_device_train_batch_size,
        shuffle=True,
        collate_fn=CausalLMCollator(tokenizer),
    )

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        trainable_parameters,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    update_steps_per_epoch = max(
        1,
        math.ceil(len(train_dataloader) / config.training.gradient_accumulation_steps),
    )
    total_training_steps = update_steps_per_epoch * config.training.num_train_epochs
    warmup_steps = int(total_training_steps * config.training.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    history: list[dict[str, float]] = []
    best_eval_metrics = {"accuracy": -1.0}
    best_adapter_dir = output_dir / "best_adapter"

    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, config.training.num_train_epochs + 1):
        progress = tqdm(train_dataloader, desc=f"Training epoch {epoch}", leave=False)
        epoch_loss_sum = 0.0

        for step, batch in enumerate(progress, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            epoch_loss_sum += loss.item()

            scaled_loss = loss / config.training.gradient_accumulation_steps
            scaled_loss.backward()

            should_step = (
                step % config.training.gradient_accumulation_steps == 0
                or step == len(train_dataloader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, config.training.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                record = {
                    "event": "train_step",
                    "epoch": float(epoch),
                    "global_step": float(global_step),
                    "loss": float(loss.item()),
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                }
                history.append(record)

                if global_step % config.training.logging_steps == 0:
                    progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_epoch_loss = epoch_loss_sum / max(1, len(train_dataloader))
        eval_metrics, _ = evaluate_generation_model(
            model=model,
            tokenizer=tokenizer,
            examples=eval_examples,
            config=config,
            split_name="eval",
        )

        epoch_record = {
            "event": "epoch_end",
            "epoch": float(epoch),
            "global_step": float(global_step),
            "train_loss": float(avg_epoch_loss),
            "eval_accuracy": float(eval_metrics["accuracy"]),
            "eval_macro_f1": float(eval_metrics["macro_f1"]),
        }
        history.append(epoch_record)

        if eval_metrics["accuracy"] > best_eval_metrics.get("accuracy", -1.0):
            best_eval_metrics = {key: float(value) for key, value in eval_metrics.items()}
            model.save_pretrained(best_adapter_dir)

        save_json(output_dir / "training_history.json", history)

    if not best_adapter_dir.exists():
        model.save_pretrained(best_adapter_dir)

    return TrainResult(
        history=history,
        best_eval_metrics=best_eval_metrics,
        best_adapter_dir=best_adapter_dir,
    )
