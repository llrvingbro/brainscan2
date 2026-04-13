from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import ScanConfig, parse_layer_window
from .experiments import run_probe_experiment


def parse_csv_list(value: str, cast=str) -> List:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def resolve_layer_windows(
    num_hidden_layers: int,
    explicit_windows: Optional[str],
    width: int,
    stride: int,
) -> List[Optional[Tuple[int, int]]]:
    if explicit_windows and explicit_windows.strip().lower() != "auto":
        return [parse_layer_window(spec) for spec in parse_csv_list(explicit_windows, str)]

    windows: List[Optional[Tuple[int, int]]] = []
    start = 0
    while start < num_hidden_layers:
        end = min(start + width, num_hidden_layers)
        windows.append((start, end))
        if end >= num_hidden_layers:
            break
        start += stride

    last_window = windows[-1]
    if last_window is not None and last_window[1] < num_hidden_layers:
        windows.append((max(0, num_hidden_layers - width), num_hidden_layers))
    return windows


def window_to_text(window: Optional[Tuple[int, int]]) -> str:
    if window is None:
        return "auto"
    return f"{window[0]}:{window[1]}"


def run_scan_sweep(
    model,
    tokenizer,
    device,
    dataset: List[Dict[str, object]],
    output_root: Path,
    scan_tokens_list: List[int],
    metrics: List[str],
    windows: List[Optional[Tuple[int, int]]],
    aggregate_layers: str = "mean",
    top_k: int = 2,
    max_prompt_tokens: int = 256,
) -> List[Dict[str, object]]:
    runs_root = output_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=False)

    sweep_rows = []
    for scan_tokens, metric, window in product(scan_tokens_list, metrics, windows):
        scan_config = ScanConfig(
            max_new_tokens=scan_tokens,
            layer_window=window,
            aggregate_layers=aggregate_layers,
            top_k=top_k,
            metric=metric,
            max_prompt_tokens=max_prompt_tokens,
        )
        window_text = window_to_text(window)
        run_name = f"tok{scan_tokens}_{metric}_layers_{window_text.replace(':', '_')}"
        _, summary, run_dir = run_probe_experiment(
            model=model,
            tokenizer=tokenizer,
            device=device,
            dataset=dataset,
            config=scan_config,
            output_base_dir=runs_root,
            run_name=run_name,
            save_plots=False,
        )

        pairwise = summary.get("pairwise", {})
        sweep_rows.append(
            {
                "run_name": run_name,
                "scan_tokens": scan_tokens,
                "metric": metric,
                "layer_window": window_text,
                "gcs_auc": pairwise.get("gcs_auc"),
                "low_confidence_auc": pairwise.get("low_confidence_auc"),
                "gcs_mean_gap": pairwise.get("gcs_mean_gap"),
                "confidence_mean_gap": pairwise.get("confidence_mean_gap"),
                "gcs_threshold_accuracy": pairwise.get("gcs_threshold_stats", {}).get("accuracy"),
                "low_confidence_threshold_accuracy": pairwise.get("low_confidence_threshold_stats", {}).get("accuracy"),
                "model_accuracy": summary.get("overall", {}).get("model_accuracy"),
                "positive_label": pairwise.get("positive_label"),
                "negative_label": pairwise.get("negative_label"),
                "run_dir": str(run_dir),
            }
        )

    sweep_rows.sort(
        key=lambda row: (
            1.0 if row["gcs_auc"] is None else -float(row["gcs_auc"]),
            1.0 if row["gcs_mean_gap"] is None else -float(row["gcs_mean_gap"]),
        )
    )
    return sweep_rows
