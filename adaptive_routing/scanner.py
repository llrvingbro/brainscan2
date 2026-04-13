import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from .config import ScanConfig
from .geometry import GeometryStats, build_feature_matrix, compute_geometry_stats


@dataclass
class ScanResult:
    prompt: str
    generated_token_ids: List[int]
    generated_text: str
    token_probabilities: List[float]
    selected_layers: List[int]
    geometry: GeometryStats
    metrics: Dict[str, float]
    latency_ms: float


def prepare_model_input(tokenizer, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt
    return prompt


def _choose_next_token(logits: torch.Tensor, temperature: float) -> Tuple[torch.Tensor, float]:
    if temperature and temperature > 0:
        scaled = logits / temperature
        probs = torch.softmax(scaled, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
    else:
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.argmax(probs, dim=-1, keepdim=True)

    chosen_prob = float(probs.gather(-1, next_token).squeeze().item())
    return next_token, chosen_prob


def _collect_layer_state(hidden_states, selected_layers: List[int]) -> torch.Tensor:
    vectors = []
    for layer_idx in selected_layers:
        vectors.append(hidden_states[layer_idx + 1][:, -1, :].detach())
    return torch.stack(vectors, dim=1).squeeze(0)


def scan_prompt(
    model,
    tokenizer,
    prompt: str,
    config: ScanConfig,
    device: torch.device,
) -> ScanResult:
    model_input = prepare_model_input(tokenizer, prompt)
    encoded = tokenizer(
        model_input,
        return_tensors="pt",
        truncation=True,
        max_length=config.max_prompt_tokens,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    selected_layers = config.resolve_layer_indices(model.config.num_hidden_layers)

    if config.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")

    generated_ids: List[int] = []
    token_probabilities: List[float] = []
    token_layer_states: List[torch.Tensor] = []

    started_at = time.perf_counter()
    with torch.inference_mode():
        prompt_outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
        past_key_values = prompt_outputs.past_key_values
        current_token, current_prob = _choose_next_token(
            prompt_outputs.logits[:, -1, :], config.temperature
        )

        for _ in range(config.max_new_tokens):
            token_outputs = model(
                input_ids=current_token,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            past_key_values = token_outputs.past_key_values
            token_layer_states.append(
                _collect_layer_state(token_outputs.hidden_states, selected_layers).cpu()
            )
            generated_ids.append(int(current_token.item()))
            token_probabilities.append(current_prob)
            current_token, current_prob = _choose_next_token(
                token_outputs.logits[:, -1, :], config.temperature
            )

    latency_ms = (time.perf_counter() - started_at) * 1000.0
    stacked_states = torch.stack(token_layer_states, dim=0)
    feature_matrix = build_feature_matrix(
        stacked_states,
        aggregate_layers=config.aggregate_layers,
    )
    geometry = compute_geometry_stats(
        feature_matrix,
        top_k=config.top_k,
        metric=config.metric,
    )

    metrics = dict(geometry.metrics)
    mean_prob = sum(token_probabilities) / max(len(token_probabilities), 1)
    metrics["mean_token_probability"] = mean_prob
    metrics["mean_token_surprisal"] = float(
        -torch.log(torch.tensor(token_probabilities).clamp_min(1e-8)).mean().item()
    )

    return ScanResult(
        prompt=prompt,
        generated_token_ids=generated_ids,
        generated_text=tokenizer.decode(generated_ids, skip_special_tokens=True),
        token_probabilities=token_probabilities,
        selected_layers=selected_layers,
        geometry=geometry,
        metrics=metrics,
        latency_ms=latency_ms,
    )


def generate_completion(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 64,
    prefix_token_ids: Optional[List[int]] = None,
) -> str:
    model_input = prepare_model_input(tokenizer, prompt)
    encoded = tokenizer(model_input, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    if prefix_token_ids:
        prefix = torch.tensor([prefix_token_ids], dtype=torch.long, device=device)
        input_ids = torch.cat([input_ids, prefix], dim=1)

    attention_mask = torch.ones_like(input_ids, device=device)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    continuation = generated[0, input_ids.size(1) :]
    return tokenizer.decode(continuation, skip_special_tokens=True)
