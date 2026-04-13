from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    dtype: torch.dtype


def resolve_device(device_name: str = "auto") -> torch.device:
    normalized = device_name.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(normalized)


def resolve_dtype(
    dtype_name: str = "auto",
    device: Optional[torch.device] = None,
) -> torch.dtype:
    normalized = dtype_name.lower()
    if normalized == "auto":
        if device is not None and device.type == "cuda":
            return torch.float16
        return torch.float32

    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[normalized]


def _format_load_error(stage: str, exc: Exception) -> RuntimeError:
    message = str(exc)
    network_markers = [
        "ProxyError",
        "ConnectionResetError",
        "MaxRetryError",
        "HTTPSConnectionPool",
        "huggingface.co",
    ]
    if any(marker in message for marker in network_markers):
        return RuntimeError(
            f"Failed to reach Hugging Face while loading the {stage}. "
            "Fix your proxy/network settings, or download the model first and rerun with "
            "a local model path or --local-files-only."
        )
    return RuntimeError(f"Failed to load the {stage}: {message}")


def load_model_and_tokenizer(
    model_name: str,
    device_name: str = "auto",
    dtype_name: str = "auto",
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
) -> LoadedModel:
    device = resolve_device(device_name)
    dtype = resolve_dtype(dtype_name, device=device)
    pretrained_target = Path(model_name) if Path(model_name).exists() else model_name

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_target,
            use_fast=True,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    except Exception as exc:
        raise _format_load_error("tokenizer", exc) from exc

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_target,
            torch_dtype=dtype,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    except Exception as exc:
        raise _format_load_error("model weights", exc) from exc

    model.to(device)
    model.eval()
    model.config.output_hidden_states = True

    return LoadedModel(model=model, tokenizer=tokenizer, device=device, dtype=dtype)
