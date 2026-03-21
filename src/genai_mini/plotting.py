from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def _moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1 or len(values) < window:
        return values[:]
    averaged: list[float] = []
    running_sum = sum(values[:window])
    averaged.append(running_sum / window)
    for index in range(window, len(values)):
        running_sum += values[index] - values[index - window]
        averaged.append(running_sum / window)
    prefix = [averaged[0]] * (window - 1)
    return prefix + averaged


def plot_training_history(history: list[dict[str, float]], output_path: str | Path) -> None:
    train_steps = [row for row in history if row.get("event") == "train_step"]
    epoch_rows = [row for row in history if row.get("event") == "epoch_end"]

    if not train_steps:
        return

    steps = [row["global_step"] for row in train_steps]
    losses = [row["loss"] for row in train_steps]
    smooth_window = max(3, min(15, len(losses) // 10 if len(losses) >= 10 else 3))
    smoothed_losses = _moving_average(losses, smooth_window)

    figure, axis_left = plt.subplots(figsize=(8, 5))
    axis_left.plot(steps, losses, color="#9ecae1", linewidth=1.2, alpha=0.65, label="Raw loss")
    axis_left.plot(steps, smoothed_losses, color="#1f77b4", linewidth=2.3, label=f"Smoothed loss (window={smooth_window})")
    axis_left.set_title("OFT Training Loss")
    axis_left.set_xlabel("Optimizer step")
    axis_left.set_ylabel("Loss", color="#1f77b4")
    axis_left.tick_params(axis="y", labelcolor="#1f77b4")
    axis_left.grid(alpha=0.25)
    axis_left.legend(loc="upper right")

    if epoch_rows:
        axis_right = axis_left.twinx()
        axis_right.plot(
            [row["global_step"] for row in epoch_rows],
            [row["eval_accuracy"] for row in epoch_rows],
            color="#d62728",
            marker="o",
            linewidth=1.8,
        )
        axis_right.set_ylabel("Eval accuracy", color="#d62728")
        axis_right.tick_params(axis="y", labelcolor="#d62728")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_before_after_metrics(
    baseline_metrics: dict[str, float],
    finetuned_metrics: dict[str, float],
    output_path: str | Path,
) -> None:
    metrics = ["accuracy", "macro_f1"]
    before_values = [baseline_metrics.get(metric, 0.0) for metric in metrics]
    after_values = [finetuned_metrics.get(metric, 0.0) for metric in metrics]

    positions = range(len(metrics))
    width = 0.35

    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar([position - width / 2 for position in positions], before_values, width=width, label="Base model")
    axis.bar([position + width / 2 for position in positions], after_values, width=width, label="OFT fine-tuned")

    axis.set_xticks(list(positions))
    axis.set_xticklabels(metrics)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Score")
    axis.set_title("SST-2 performance before and after OFT")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
