from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from genai_mini.config import DataConfig, ModelConfig
from genai_mini.prompts import LABEL_TEXT, build_prompt


def load_sst2_splits(config: DataConfig) -> dict[str, Dataset]:
    dataset = load_dataset(config.dataset_name, config.dataset_config_name)

    shuffled_train = dataset["train"].shuffle(seed=config.seed)
    shuffled_validation = dataset["validation"].shuffle(seed=config.seed)

    train_end = min(config.max_train_samples, len(shuffled_train))
    eval_end = min(train_end + config.max_eval_samples, len(shuffled_train))
    test_end = min(config.max_test_samples, len(shuffled_validation))

    train_split = shuffled_train.select(range(train_end))
    eval_split = shuffled_train.select(range(train_end, eval_end))
    test_split = shuffled_validation.select(range(test_end))

    if len(train_split) == 0:
        raise ValueError("Training split is empty. Increase max_train_samples.")
    if len(eval_split) == 0:
        raise ValueError("Eval split is empty. Increase max_eval_samples or reduce max_train_samples.")
    if len(test_split) == 0:
        raise ValueError("Test split is empty. Increase max_test_samples.")

    return {
        "train": train_split,
        "eval": eval_split,
        "test": test_split,
    }


def prepare_training_dataset(
    dataset: Dataset,
    tokenizer: Any,
    data_config: DataConfig,
    model_config: ModelConfig,
) -> Dataset:
    eos_token = tokenizer.eos_token or ""

    def _tokenize_example(example: dict[str, Any]) -> dict[str, Any]:
        label_text = LABEL_TEXT[int(example[data_config.label_column])]
        prompt = build_prompt(
            example[data_config.text_column],
            tokenizer=tokenizer,
            use_chat_template=model_config.use_chat_template,
        )

        completion_ids = tokenizer(
            f" {label_text}{eos_token}",
            add_special_tokens=False,
        )["input_ids"]
        max_prompt_length = model_config.max_seq_length - len(completion_ids)
        if max_prompt_length <= 0:
            raise ValueError("max_seq_length is too small for the prompt and completion tokens.")

        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=max_prompt_length,
        )["input_ids"]

        input_ids = prompt_ids + completion_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + completion_ids,
            "prompt": prompt,
            "label_text": label_text,
            "sentence": example[data_config.text_column],
        }

    return dataset.map(
        _tokenize_example,
        remove_columns=dataset.column_names,
        desc="Tokenizing training data",
    )


def build_generation_examples(
    dataset: Dataset,
    tokenizer: Any,
    data_config: DataConfig,
    model_config: ModelConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for example in dataset:
        label_id = int(example[data_config.label_column])
        rows.append(
            {
                "sentence": example[data_config.text_column],
                "label_id": label_id,
                "label_text": LABEL_TEXT[label_id],
                "prompt": build_prompt(
                    example[data_config.text_column],
                    tokenizer=tokenizer,
                    use_chat_template=model_config.use_chat_template,
                ),
            }
        )
    return rows
