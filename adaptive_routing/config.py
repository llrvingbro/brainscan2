from dataclasses import dataclass
from typing import List, Optional, Tuple


def parse_layer_window(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    if spec is None:
        return None

    normalized = spec.strip().lower()
    if not normalized or normalized in {"auto", "middle"}:
        return None

    if ":" not in normalized:
        raise ValueError("Layer window must look like 'start:end' or be 'auto'.")

    start_text, end_text = normalized.split(":", 1)
    return int(start_text), int(end_text)


@dataclass(frozen=True)
class ScanConfig:
    max_new_tokens: int = 8
    layer_window: Optional[Tuple[int, int]] = None
    aggregate_layers: str = "mean"
    top_k: int = 2
    metric: str = "tail_ratio"
    temperature: float = 0.0
    max_prompt_tokens: int = 256

    def resolve_layer_indices(self, num_hidden_layers: int) -> List[int]:
        if num_hidden_layers <= 0:
            raise ValueError("Model must expose at least one hidden layer.")

        if self.layer_window is None:
            width = min(4, num_hidden_layers)
            start = max(0, (num_hidden_layers - width) // 2)
            return list(range(start, start + width))

        start, end = self.layer_window
        if start < 0:
            start += num_hidden_layers
        if end < 0:
            end += num_hidden_layers

        start = max(0, min(start, num_hidden_layers - 1))
        end = max(start + 1, min(end, num_hidden_layers))
        return list(range(start, end))
