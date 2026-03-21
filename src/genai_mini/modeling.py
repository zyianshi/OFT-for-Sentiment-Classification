from __future__ import annotations

from typing import Any

import torch
from peft import OFTConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

COMMON_TARGET_MODULES = (
    "q_proj",
    "v_proj",
    "k_proj",
    "o_proj",
    "up_proj",
    "down_proj",
    "gate_proj",
)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer(model_name_or_path: str, trust_remote_code: bool = False) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(model_name_or_path: str, trust_remote_code: bool = False) -> torch.nn.Module:
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    model.config.use_cache = False
    return model


def _linear_suffixes(model: torch.nn.Module) -> set[str]:
    return {
        name.split(".")[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }


def resolve_target_modules(model: torch.nn.Module, requested: list[str] | str | None) -> list[str] | str:
    if requested == "all-linear":
        return requested

    available = _linear_suffixes(model)

    if requested in (None, [], ["auto"]):
        inferred = [name for name in ("q_proj", "v_proj") if name in available]
        if inferred:
            return inferred
        inferred = [name for name in COMMON_TARGET_MODULES if name in available]
        if inferred:
            return inferred[:2]
        return "all-linear"

    if isinstance(requested, str):
        requested = [requested]

    missing = [module_name for module_name in requested if module_name not in available]
    if missing:
        raise ValueError(
            "Requested target_modules are not present in the model: "
            f"{missing}. Available linear suffixes include: {sorted(available)}"
        )
    return requested


def validate_block_size(
    model: torch.nn.Module,
    target_modules: list[str] | str,
    oft_block_size: int,
) -> None:
    if target_modules == "all-linear":
        candidates = [
            (name, module.in_features)
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear) and not name.endswith("lm_head")
        ]
    else:
        target_suffixes = set(target_modules)
        candidates = [
            (name, module.in_features)
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in target_suffixes
        ]

    invalid = [(name, in_features) for name, in_features in candidates if in_features % oft_block_size != 0]
    if invalid:
        raise ValueError(
            "oft_block_size must divide each target layer input size. Invalid layers: "
            + ", ".join(f"{name} (in_features={in_features})" for name, in_features in invalid)
        )


def build_oft_model(model: torch.nn.Module, config: Any) -> tuple[torch.nn.Module, list[str] | str]:
    target_modules = resolve_target_modules(model, config.model.target_modules)
    validate_block_size(model, target_modules, config.peft.oft_block_size)

    adapter_config = OFTConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.peft.r,
        oft_block_size=config.peft.oft_block_size,
        module_dropout=config.peft.module_dropout,
        target_modules=target_modules,
        bias=config.peft.bias,
        coft=config.peft.coft,
        eps=config.peft.eps,
        block_share=config.peft.block_share,
        use_cayley_neumann=config.peft.use_cayley_neumann,
        num_cayley_neumann_terms=config.peft.num_cayley_neumann_terms,
    )
    wrapped_model = get_peft_model(model, adapter_config)
    return wrapped_model, target_modules


def load_adapter_for_inference(
    model_name_or_path: str,
    adapter_path: str,
    trust_remote_code: bool = False,
) -> torch.nn.Module:
    base_model = load_base_model(model_name_or_path, trust_remote_code=trust_remote_code)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model
