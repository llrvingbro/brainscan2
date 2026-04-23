import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = str(ROOT / "outputs" / "formal_sweeps")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import (
    add_config_argument,
    ensure_run_dir,
    load_formal_dataset,
    load_model_and_tokenizer,
    load_prepared_dataset_bundle,
    materialize_dataset_labels,
    parse_args_with_config,
    parse_csv_list,
    prepare_runtime_dirs,
    resolve_output_dir,
    resolve_layer_windows,
    run_scan_sweep,
    save_prepared_dataset_bundle,
    select_dataset_split,
    summarize_dataset_splits,
    window_to_text,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a formal parameter sweep for hidden-state geometry routing."
    )
    add_config_argument(parser)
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
        help="Optional data-disk root. When set, the default cache becomes <data-root>/hf-cache and outputs default to <data-root>/outputs/...",
    )
    parser.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache directory.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only read local files or local cache, without any network request.",
    )
    parser.add_argument(
        "--prepared-dataset",
        default=None,
        help="Path to prepared_dataset_bundle.json or prepared_dataset.json.",
    )
    parser.add_argument(
        "--dataset-loader",
        default="json",
        choices=["json", "gsm8k"],
        help="Load a local JSON/JSONL dataset or the GSM8K benchmark via Hugging Face datasets.",
    )
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "data" / "local_objective_tasks.json"),
        help="Raw dataset path used only when --prepared-dataset is not provided.",
    )
    parser.add_argument(
        "--hf-dataset",
        default="openai/gsm8k",
        help="Hugging Face dataset id used when --dataset-loader=gsm8k.",
    )
    parser.add_argument(
        "--hf-config",
        default="main",
        help="Hugging Face dataset config used when --dataset-loader=gsm8k.",
    )
    parser.add_argument(
        "--dataset-split",
        default="all",
        choices=["all", "calibration", "test"],
        help="Which prepared split to sweep. Use calibration for tuning and test for held-out reporting.",
    )
    parser.add_argument(
        "--calibration-ratio",
        type=float,
        default=0.5,
        help="Random calibration split ratio for local JSON datasets without an explicit split.",
    )
    parser.add_argument("--calibration-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--calibration-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--answer-max-new-tokens",
        type=int,
        default=96,
        help="Max new tokens used when auto-judging raw objective tasks.",
    )
    parser.add_argument(
        "--scan-prompt-mode",
        default="judging",
        choices=["original", "judging", "cot"],
        help="Prompt mode used for both auto-judging and later hidden-state scans.",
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
        "--hybrid-alphas",
        default="0.3,0.5,0.7",
        help="Comma-separated alpha values to evaluate for hybrid routing during calibration sweep.",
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
        help="Base directory for formal sweep outputs. Defaults to the repo outputs dir, or <data-root>/outputs/formal_sweeps when --data-root is set.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional fixed output directory name.",
    )
    return parser


def _resolve_dataset(args, loaded):
    if args.prepared_dataset:
        dataset, label_summary, metadata = load_prepared_dataset_bundle(Path(args.prepared_dataset))
        source_info = {
            "mode": "prepared_bundle",
            "prepared_dataset_path": str(Path(args.prepared_dataset).resolve()),
            "prepared_metadata": metadata,
        }
        return dataset, label_summary, source_info

    raw_dataset, dataset_source = load_formal_dataset(
        dataset_loader=args.dataset_loader,
        dataset_path=Path(args.dataset),
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        cache_dir=args.cache_dir,
        calibration_ratio=args.calibration_ratio,
        calibration_size=args.calibration_size,
        test_size=args.test_size,
        calibration_limit=args.calibration_limit,
        test_limit=args.test_limit,
        seed=args.seed,
        local_files_only=args.local_files_only,
    )
    prepared_dataset, label_summary = materialize_dataset_labels(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        device=loaded.device,
        dataset=raw_dataset,
        answer_max_new_tokens=args.answer_max_new_tokens,
        scan_prompt_mode=args.scan_prompt_mode,
    )
    source_info = {
        "mode": "auto_prepared",
        "dataset_source": dataset_source,
        "answer_max_new_tokens": args.answer_max_new_tokens,
        "scan_prompt_mode": args.scan_prompt_mode,
    }
    return prepared_dataset, label_summary, source_info


def _write_csv(rows, path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _as_float(value):
    if value is None or value == "":
        return None
    return float(value)


def _scan_config_from_row(row, args) -> dict:
    return {
        "max_new_tokens": int(row["scan_tokens"]),
        "layer_window": row["layer_window"],
        "aggregate_layers": args.aggregate_layers,
        "metric": row["metric"],
        "top_k": args.top_k,
        "max_prompt_tokens": args.max_prompt_tokens,
    }


def _hybrid_selection_payload(row, selection_metric: str):
    if selection_metric == "hybrid_auc":
        return {
            "hybrid_alpha": _as_float(row.get("hybrid_alpha_for_auc")),
            "hybrid_auc": _as_float(row.get("hybrid_auc")),
            "hybrid_threshold_accuracy": _as_float(row.get("hybrid_threshold_accuracy_for_auc")),
            "hybrid_threshold_balanced_accuracy": _as_float(row.get("hybrid_threshold_balanced_accuracy_for_auc")),
            "hybrid_threshold": _as_float(row.get("suggested_hybrid_threshold_for_auc")),
        }
    return {
        "hybrid_alpha": _as_float(row.get("hybrid_alpha_for_balanced_accuracy")),
        "hybrid_auc": _as_float(row.get("hybrid_auc_for_balanced_accuracy")),
        "hybrid_threshold_accuracy": _as_float(row.get("hybrid_threshold_accuracy")),
        "hybrid_threshold_balanced_accuracy": _as_float(row.get("hybrid_threshold_balanced_accuracy")),
        "hybrid_threshold": _as_float(row.get("suggested_hybrid_threshold_for_balanced_accuracy")),
    }


def _decision_entry(row, args, selection_metric: str) -> dict:
    scores = {
        "gcs_auc": _as_float(row.get("gcs_auc")),
        "low_confidence_auc": _as_float(row.get("low_confidence_auc")),
        "gcs_threshold_accuracy": _as_float(row.get("gcs_threshold_accuracy")),
        "gcs_threshold_balanced_accuracy": _as_float(row.get("gcs_threshold_balanced_accuracy")),
        "low_confidence_threshold_accuracy": _as_float(row.get("low_confidence_threshold_accuracy")),
        "low_confidence_threshold_balanced_accuracy": _as_float(row.get("low_confidence_threshold_balanced_accuracy")),
        "hybrid_auc": _as_float(row.get("hybrid_auc")),
        "hybrid_threshold_accuracy": _as_float(row.get("hybrid_threshold_accuracy")),
        "hybrid_threshold_balanced_accuracy": _as_float(row.get("hybrid_threshold_balanced_accuracy")),
    }
    fixed_thresholds = {
        "gcs": {
            "threshold": _as_float(row.get("suggested_threshold")),
            "score": "gcs",
            "route_when": "score >= threshold",
        },
        "low_confidence": {
            "threshold": _as_float(row.get("suggested_low_confidence_threshold")),
            "score": "1 - mean_token_probability",
            "route_when": "score >= threshold",
        },
    }

    entry = {
        "selection_metric": selection_metric,
        "run_name": row["run_name"],
        "run_dir": row.get("run_dir"),
        "scan_config": _scan_config_from_row(row, args),
        "scores": scores,
        "fixed_thresholds": fixed_thresholds,
    }

    if selection_metric in {"hybrid_auc", "hybrid_threshold_balanced_accuracy"}:
        hybrid_payload = _hybrid_selection_payload(row, selection_metric)
        entry["hybrid_alpha"] = hybrid_payload["hybrid_alpha"]
        entry["scores"]["hybrid_auc"] = hybrid_payload["hybrid_auc"]
        entry["scores"]["hybrid_threshold_accuracy"] = hybrid_payload["hybrid_threshold_accuracy"]
        entry["scores"]["hybrid_threshold_balanced_accuracy"] = hybrid_payload["hybrid_threshold_balanced_accuracy"]
        fixed_thresholds["hybrid"] = {
            "threshold": hybrid_payload["hybrid_threshold"],
            "score": "alpha * (gcs / gcs_threshold) + (1 - alpha) * ((1 - mean_token_probability) / low_confidence_threshold)",
            "route_when": "score >= threshold",
            "alpha": hybrid_payload["hybrid_alpha"],
            "component_thresholds": {
                "gcs": fixed_thresholds["gcs"]["threshold"],
                "low_confidence": fixed_thresholds["low_confidence"]["threshold"],
            },
        }

    return entry


_SELECTION_COLUMNS = {
    "selected_by_gcs_auc": "gcs_auc",
    "selected_by_low_confidence_auc": "low_confidence_auc",
    "selected_by_gcs_balanced_accuracy": "gcs_threshold_balanced_accuracy",
    "selected_by_low_confidence_balanced_accuracy": "low_confidence_threshold_balanced_accuracy",
    "selected_by_hybrid_auc": "hybrid_auc",
    "selected_by_hybrid_balanced_accuracy": "hybrid_threshold_balanced_accuracy",
}


def _best_row_by_metric(rows, metric_key: str):
    return sorted(
        rows,
        key=lambda row: -float(row.get(metric_key) or 0.0),
    )[0]


def _write_calibration_decision(rows, path: Path, manifest: dict, args) -> dict:
    if not rows:
        payload = {"task": "calibration_decision", "manifest": manifest, "error": "no_sweep_rows"}
        write_json(path, payload)
        return payload

    payload = {
        "task": "calibration_decision",
        "manifest": manifest,
    }
    for selection_key, metric_key in _SELECTION_COLUMNS.items():
        payload[selection_key] = _decision_entry(
            _best_row_by_metric(rows, metric_key),
            args,
            metric_key,
        )
    write_json(path, payload)
    return payload


def main() -> None:
    parser = build_parser()
    args = parse_args_with_config(parser)
    args.output_dir = resolve_output_dir(
        output_dir=args.output_dir,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        data_root=args.data_root,
        relative_subdir="formal_sweeps",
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
    dataset, label_summary, source_info = _resolve_dataset(args, loaded)
    selected_dataset = select_dataset_split(dataset, args.dataset_split)

    scan_tokens_list = parse_csv_list(args.scan_tokens_list, int)
    metrics = parse_csv_list(args.metrics, str)
    hybrid_alphas = parse_csv_list(args.hybrid_alphas, float)
    windows = resolve_layer_windows(
        num_hidden_layers=loaded.model.config.num_hidden_layers,
        explicit_windows=args.layer_windows,
        width=args.window_width,
        stride=args.window_stride,
    )

    output_root = ensure_run_dir(Path(args.output_dir), "formal_sweep", run_name=args.run_name)
    save_prepared_dataset_bundle(
        output_dir=output_root,
        dataset=selected_dataset,
        label_summary=label_summary,
        metadata={
            "task": "formal_sweep_dataset_snapshot",
            "config_path": str(Path(args.config).resolve()) if args.config else None,
            "model": args.model,
            "device": str(loaded.device),
            "dtype": str(loaded.dtype),
            "dataset_source": source_info,
            "dataset_split": args.dataset_split,
            "selected_split_counts": summarize_dataset_splits(selected_dataset),
        },
    )

    sweep_rows = run_scan_sweep(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        device=loaded.device,
        dataset=selected_dataset,
        output_root=output_root,
        scan_tokens_list=scan_tokens_list,
        metrics=metrics,
        windows=windows,
        aggregate_layers=args.aggregate_layers,
        top_k=args.top_k,
        max_prompt_tokens=args.max_prompt_tokens,
        hybrid_alphas=hybrid_alphas,
    )
    _write_csv(sweep_rows, output_root / "sweep_results.csv")

    manifest = {
        "task": "run_formal_sweep",
        "config_path": str(Path(args.config).resolve()) if args.config else None,
        "model": args.model,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype),
        "data_root": args.data_root,
        "local_files_only": bool(args.local_files_only),
        "cache_dir": args.cache_dir,
        "dataset_source": source_info,
        "dataset_split": args.dataset_split,
        "selected_split_counts": summarize_dataset_splits(selected_dataset),
        "scan_tokens_list": scan_tokens_list,
        "metrics": metrics,
        "hybrid_alphas": hybrid_alphas,
        "layer_windows": [window_to_text(window) for window in windows],
        "aggregate_layers": args.aggregate_layers,
        "top_k": args.top_k,
        "max_prompt_tokens": args.max_prompt_tokens,
        "scan_prompt_mode": getattr(args, "scan_prompt_mode", None),
    }
    decision_payload = _write_calibration_decision(
        sweep_rows,
        output_root / "calibration_decision.json",
        manifest,
        args,
    )
    summary_payload = {
        "manifest": manifest,
        "label_prep": label_summary,
        "best_by_gcs_auc": sweep_rows[:5],
        "calibration_decision": decision_payload,
    }
    write_json(output_root / "sweep_manifest.json", manifest)
    write_json(output_root / "sweep_summary.json", summary_payload)

    print(f"Formal sweep outputs saved to: {output_root}")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
