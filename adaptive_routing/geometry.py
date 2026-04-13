from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch


@dataclass
class GeometryStats:
    feature_matrix: torch.Tensor
    gram_matrix: torch.Tensor
    eigenvalues: torch.Tensor
    metrics: Dict[str, float]


def build_feature_matrix(
    token_layer_states: torch.Tensor,
    aggregate_layers: str = "mean",
) -> torch.Tensor:
    if token_layer_states.ndim != 3:
        raise ValueError(
            "token_layer_states must have shape [num_tokens, num_layers, hidden_size]."
        )

    if aggregate_layers == "mean":
        return token_layer_states.mean(dim=1)
    if aggregate_layers == "last":
        return token_layer_states[:, -1, :]

    raise ValueError(f"Unsupported layer aggregation mode: {aggregate_layers}")


def _compute_spectral_entropy(eigenvalues: torch.Tensor, eps: float = 1e-8) -> float:
    total = float(eigenvalues.sum().item())
    if total <= eps:
        return 0.0

    probs = eigenvalues / total
    probs = probs.clamp_min(eps)
    entropy = -(probs * probs.log()).sum()
    normalizer = torch.log(
        torch.tensor(float(len(eigenvalues)), dtype=eigenvalues.dtype)
    ).clamp_min(eps)
    return float((entropy / normalizer).item())


def _stable_eigenvalues(gram_matrix: torch.Tensor) -> torch.Tensor:
    gram_numpy = gram_matrix.detach().cpu().numpy()
    eigenvalues = np.linalg.eigvalsh(gram_numpy)
    eigenvalues = np.clip(eigenvalues[::-1], a_min=0.0, a_max=None)
    return torch.from_numpy(eigenvalues.astype(np.float32))


def compute_geometry_stats(
    feature_matrix: torch.Tensor,
    top_k: int = 2,
    metric: str = "tail_ratio",
    eps: float = 1e-8,
) -> GeometryStats:
    if feature_matrix.ndim != 2:
        raise ValueError("feature_matrix must have shape [num_tokens, hidden_size].")

    centered = feature_matrix.float() - feature_matrix.float().mean(
        dim=0, keepdim=True
    )
    gram_matrix = centered @ centered.T
    if centered.size(0) > 1:
        gram_matrix = gram_matrix / float(centered.size(0) - 1)

    eigenvalues = _stable_eigenvalues(gram_matrix)

    total_energy = float(eigenvalues.sum().item())
    tail_start = min(max(top_k, 0), eigenvalues.numel())
    if total_energy <= eps:
        tail_ratio = 0.0
        top1_ratio = 0.0
    else:
        tail_ratio = float((eigenvalues[tail_start:].sum() / total_energy).item())
        top1_ratio = float((eigenvalues[0] / total_energy).item())

    spectral_entropy = _compute_spectral_entropy(eigenvalues, eps=eps)
    effective_rank = float(torch.exp(torch.tensor(spectral_entropy)).item())

    if metric == "tail_ratio":
        gcs = tail_ratio
    elif metric == "spectral_entropy":
        gcs = spectral_entropy
    else:
        raise ValueError(f"Unsupported geometry metric: {metric}")

    metrics = {
        "gcs": gcs,
        "tail_ratio": tail_ratio,
        "spectral_entropy": spectral_entropy,
        "top1_ratio": top1_ratio,
        "effective_rank_proxy": effective_rank,
    }
    return GeometryStats(
        feature_matrix=feature_matrix.cpu(),
        gram_matrix=gram_matrix.cpu(),
        eigenvalues=eigenvalues.cpu(),
        metrics=metrics,
    )
