import argparse
import csv
import json
import sys
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = str(ROOT / "outputs")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import (
    ScanConfig,
    load_model_and_tokenizer,
    load_probe_dataset,
    materialize_dataset_labels,
    parse_layer_window,
    prepare_runtime_dirs,
    resolve_output_dir,
    run_probe_experiment,
)


def _parse_csv_list(value: str, cast=str) -> List:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def _resolve_windows(
    num_hidden_layers: int,
    explicit_windows: Optional[str],
    width: int,
    stride: int,
) -> List[Optional[Tuple[int, int]]]:
    if explicit_windows and explicit_windows.strip().lower() != "auto":
        return [parse_layer_window(spec) for spec in _parse_csv_list(explicit_windows, str)]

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


def _window_to_text(window: Optional[Tuple[int, int]]) -> str:
    if window is None:
        return "auto"
    return f"{window[0]}:{window[1]}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep scan settings to find the strongest GCS signal on a local dataset."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model name or local model path.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional data-disk root. When set, the default cache becomes <data-root>/hf-cache and outputs default to <data-root>/outputs.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only read local files or local cache, without any network request.",
    )
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "data" / "local_objective_tasks.json"),
        help="Path to a JSON list with prompt/label items or prompt/expected_answer items.",
    )
    parser.add_argument(
        "--answer-max-new-tokens",
        type=int,
        default=64,
        help="Max new tokens used when auto-judging objective tasks.",
    )
    parser.add_argument(
        "--scan-prompt-mode",
        default="judging",
        choices=["original", "judging", "cot"],
        help="Prompt mode used for both auto-judging and hidden-state scans.",
    )
    parser.add_argument(
        "--scan-tokens-list",
        default="6,8,10",
        help="Comma-separated scan token counts, e.g. 6,8,10.",
    )
    parser.add_argument(
        "--metrics",
        default="tail_ratio,spectral_entropy",
        help="Comma-separated geometry metrics.",
    )
    parser.add_argument(
        "--layer-windows",
        default="auto",
        help="Comma-separated layer windows like 0:4,4:8 or 'auto'.",
    )
    parser.add_argument("--window-width", type=int, default=4)
    parser.add_argument("--window-stride", type=int, default=4)
    parser.add_argument(
        "--aggregate-layers",
        default="mean",
        choices=["mean", "last"],
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-prompt-tokens", type=int, default=256)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Base directory for sweep outputs. Defaults to the repo outputs dir, or <data-root>/outputs when --data-root is set.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.output_dir = resolve_output_dir(
        output_dir=args.output_dir,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        data_root=args.data_root,
        relative_subdir=None,
    )
    args.cache_dir, _ = prepare_runtime_dirs(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        data_root=args.data_root,
    )

    loaded = load_model_and_tokenizer(
        model_name=args.model,
        device_name=args.device,
        dtype_name=args.dtype,
        local_files_only=args.local_files_only,
        cache_dir=args.cache_dir,
    )
    dataset = load_probe_dataset(Path(args.dataset))
    prepared_dataset, label_summary = materialize_dataset_labels(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        device=loaded.device,
        dataset=dataset,
        answer_max_new_tokens=args.answer_max_new_tokens,
        scan_prompt_mode=args.scan_prompt_mode,
    )

    scan_tokens_list = _parse_csv_list(args.scan_tokens_list, int)
    metrics = _parse_csv_list(args.metrics, str)
    windows = _resolve_windows(
        num_hidden_layers=loaded.model.config.num_hidden_layers,
        explicit_windows=args.layer_windows,
        width=args.window_width,
        stride=args.window_stride,
    )

    sweep_root = Path(args.output_dir) / f"sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    runs_root = sweep_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=False)

    with (sweep_root / "prepared_dataset.json").open("w", encoding="utf-8-sig") as handle:
        json.dump(prepared_dataset, handle, indent=2)

    sweep_rows = []
    for scan_tokens, metric, window in product(scan_tokens_list, metrics, windows):
        scan_config = ScanConfig(
            max_new_tokens=scan_tokens,
            layer_window=window,
            aggregate_layers=args.aggregate_layers,
            top_k=args.top_k,
            metric=metric,
            max_prompt_tokens=args.max_prompt_tokens,
        )
        window_text = _window_to_text(window)
        run_name = f"tok{scan_tokens}_{metric}_layers_{window_text.replace(':', '_')}"
        _, summary, run_dir = run_probe_experiment(
            model=loaded.model,
            tokenizer=loaded.tokenizer,
            device=loaded.device,
            dataset=prepared_dataset,
            config=scan_config,
            output_base_dir=runs_root,
            run_name=run_name,
            save_plots=False,
        )

        pairwise = summary.get("pairwise", {})
        row = {
            "run_name": run_name,
            "scan_tokens": scan_tokens,
            "metric": metric,
            "layer_window": window_text,
            "gcs_auc": pairwise.get("gcs_auc"),
            "low_confidence_auc": pairwise.get("low_confidence_auc"),
            "suggested_threshold": pairwise.get("suggested_threshold"),
            "suggested_low_confidence_threshold": pairwise.get("suggested_low_confidence_threshold"),
            "gcs_mean_gap": pairwise.get("gcs_mean_gap"),
            "confidence_mean_gap": pairwise.get("confidence_mean_gap"),
            "gcs_threshold_accuracy": pairwise.get("gcs_threshold_stats", {}).get("accuracy"),
            "gcs_threshold_balanced_accuracy": pairwise.get("gcs_threshold_stats", {}).get("balanced_accuracy"),
            "low_confidence_threshold_accuracy": pairwise.get("low_confidence_threshold_stats", {}).get("accuracy"),
            "low_confidence_threshold_balanced_accuracy": pairwise.get("low_confidence_threshold_stats", {}).get("balanced_accuracy"),
            "model_accuracy": summary.get("overall", {}).get("model_accuracy"),
            "positive_label": pairwise.get("positive_label"),
            "negative_label": pairwise.get("negative_label"),
            "run_dir": str(run_dir),
        }
        sweep_rows.append(row)

    sweep_rows.sort(
        key=lambda row: (
            1.0 if row["gcs_auc"] is None else -float(row["gcs_auc"]),
            1.0 if row["gcs_mean_gap"] is None else -float(row["gcs_mean_gap"]),
        )
    )

    with (sweep_root / "sweep_results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    summary_payload = {
        "model": args.model,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype),
        "label_prep": label_summary,
        "scan_prompt_mode": args.scan_prompt_mode,
        "scan_tokens_list": scan_tokens_list,
        "metrics": metrics,
        "layer_windows": [_window_to_text(window) for window in windows],
        "best_by_gcs_auc": sweep_rows[:5],
    }
    with (sweep_root / "sweep_summary.json").open("w", encoding="utf-8-sig") as handle:
        json.dump(summary_payload, handle, indent=2)

    print(f"Sweep outputs saved to: {sweep_root}")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
