from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name_or_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    trust_remote_code: bool = False
    use_chat_template: bool = True
    max_seq_length: int = 320
    target_modules: list[str] | str | None = field(default_factory=lambda: ["q_proj", "v_proj"])


@dataclass
class DataConfig:
    dataset_name: str = "glue"
    dataset_config_name: str = "sst2"
    text_column: str = "sentence"
    label_column: str = "label"
    max_train_samples: int = 1200
    max_eval_samples: int = 200
    max_test_samples: int = 400
    seed: int = 42


@dataclass
class TrainingConfig:
    output_dir: str = "outputs/qwen2_0_5b_oft_sst2"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_best_only: bool = True


@dataclass
class OFTAdapterConfig:
    r: int = 0
    oft_block_size: int = 16
    module_dropout: float = 0.0
    bias: str = "none"
    coft: bool = False
    eps: float = 6e-5
    block_share: bool = False
    use_cayley_neumann: bool = True
    num_cayley_neumann_terms: int = 5


@dataclass
class GenerationConfig:
    max_new_tokens: int = 3


@dataclass
class ExperimentConfig:
    experiment_name: str = "qwen2_0_5b_oft_sst2"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    peft: OFTAdapterConfig = field(default_factory=OFTAdapterConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw_config = yaml.safe_load(handle)

        return cls(
            experiment_name=raw_config.get("experiment_name", cls().experiment_name),
            model=ModelConfig(**raw_config.get("model", {})),
            data=DataConfig(**raw_config.get("data", {})),
            training=TrainingConfig(**raw_config.get("training", {})),
            peft=OFTAdapterConfig(**raw_config.get("peft", {})),
            generation=GenerationConfig(**raw_config.get("generation", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "model": vars(self.model),
            "data": vars(self.data),
            "training": vars(self.training),
            "peft": vars(self.peft),
            "generation": vars(self.generation),
        }
