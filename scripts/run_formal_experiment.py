import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = str(ROOT / "outputs" / "formal_runs")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import (
    ScanConfig,
    add_config_argument,
    load_formal_dataset,
    load_model_and_tokenizer,
    load_prepared_dataset_bundle,
    materialize_dataset_labels,
    parse_args_with_config,
    parse_layer_window,
    prepare_runtime_dirs,
    resolve_output_dir,
    run_probe_experiment,
    save_prepared_dataset_bundle,
    select_dataset_split,
    summarize_dataset_splits,
    timestamp_string,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one formal hidden-state geometry experiment on a prepared or raw dataset."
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
        help="Which prepared split to evaluate. Use calibration for tuning and test for held-out reporting.",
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
        "--calibration-decision",
        default=None,
        help="Path to calibration_decision.json from run_formal_sweep. Applies its selected scan config and fixed thresholds.",
    )
    parser.add_argument(
        "--calibration-selection",
        default="selected_by_gcs_auc",
        help=(
            "Which entry from calibration_decision.json to apply. Common values: "
            "selected_by_gcs_auc, selected_by_low_confidence_auc, "
            "selected_by_gcs_balanced_accuracy, selected_by_low_confidence_balanced_accuracy."
        ),
    )
    parser.add_argument(
        "--ignore-calibration-scan-config",
        action="store_true",
        help="Load fixed thresholds from calibration_decision.json but keep the experiment scan config unchanged.",
    )
    parser.add_argument("--gcs-threshold", type=float, default=None)
    parser.add_argument("--low-confidence-threshold", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--layer-window", default="0:4", help="Use auto or an interval like 0:4.")
    parser.add_argument(
        "--aggregate-layers",
        default="mean",
        choices=["mean", "last"],
    )
    parser.add_argument(
        "--metric",
        default="tail_ratio",
        choices=["tail_ratio", "spectral_entropy"],
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-prompt-tokens", type=int, default=256)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Base directory for formal experiment outputs. Defaults to the repo outputs dir, or <data-root>/outputs/formal_runs when --data-root is set.",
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


def _read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _threshold_from_entry(entry: dict, key: str):
    value = entry.get("fixed_thresholds", {}).get(key)
    if isinstance(value, dict):
        return value.get("threshold")
    return value



_SELECTION_COLUMNS = {
    "selected_by_gcs_auc": "gcs_auc",
    "selected_by_low_confidence_auc": "low_confidence_auc",
    "selected_by_gcs_balanced_accuracy": "gcs_threshold_balanced_accuracy",
    "selected_by_low_confidence_balanced_accuracy": "low_confidence_threshold_balanced_accuracy",
}


def _as_float(value):
    if value is None or value == "":
        return None
    return float(value)


def _scan_config_from_sweep_row(row: dict, payload: dict) -> dict:
    manifest = payload.get("manifest", {}) if isinstance(payload.get("manifest"), dict) else {}
    return {
        "max_new_tokens": int(row["scan_tokens"]),
        "layer_window": row["layer_window"],
        "aggregate_layers": manifest.get("aggregate_layers", "mean"),
        "metric": row["metric"],
        "top_k": int(manifest.get("top_k", 2)),
        "max_prompt_tokens": int(manifest.get("max_prompt_tokens", 256)),
    }


def _entry_from_sweep_row(row: dict, payload: dict, selection_key: str) -> dict:
    metric_key = _SELECTION_COLUMNS[selection_key]
    return {
        "selection_metric": metric_key,
        "run_name": row.get("run_name"),
        "run_dir": row.get("run_dir"),
        "scan_config": _scan_config_from_sweep_row(row, payload),
        "scores": {
            "gcs_auc": _as_float(row.get("gcs_auc")),
            "low_confidence_auc": _as_float(row.get("low_confidence_auc")),
            "gcs_threshold_accuracy": _as_float(row.get("gcs_threshold_accuracy")),
            "gcs_threshold_balanced_accuracy": _as_float(row.get("gcs_threshold_balanced_accuracy")),
            "low_confidence_threshold_accuracy": _as_float(row.get("low_confidence_threshold_accuracy")),
            "low_confidence_threshold_balanced_accuracy": _as_float(row.get("low_confidence_threshold_balanced_accuracy")),
        },
        "fixed_thresholds": {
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
        },
    }


def _load_selection_entry(decision_path: Path, payload: dict, selection_key: str):
    entry = payload.get(selection_key)
    if isinstance(entry, dict):
        return entry, False

    metric_key = _SELECTION_COLUMNS.get(selection_key)
    if metric_key is None:
        available = ", ".join(sorted(key for key in payload if key.startswith("selected_by_")))
        raise ValueError(
            f"Calibration decision does not contain {selection_key}. "
            f"Available selections: {available or '<none>'}."
        )

    sweep_results_path = decision_path.parent / "sweep_results.csv"
    if not sweep_results_path.exists():
        available = ", ".join(sorted(key for key in payload if key.startswith("selected_by_")))
        raise ValueError(
            f"Calibration decision does not contain {selection_key}, and no sibling sweep_results.csv was found. "
            f"Available selections: {available or '<none>'}."
        )

    with sweep_results_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Sweep results are empty: {sweep_results_path}")
    best_row = sorted(rows, key=lambda row: -float(row.get(metric_key) or 0.0))[0]
    return _entry_from_sweep_row(best_row, payload, selection_key), True


def _apply_calibration_decision(args) -> dict:
    if not args.calibration_decision:
        return {}

    decision_path = Path(args.calibration_decision)
    payload = _read_json(decision_path)
    entry, derived_from_sweep_results = _load_selection_entry(
        decision_path,
        payload,
        args.calibration_selection,
    )

    scan_config = entry.get("scan_config", {})
    applied_scan_config = False
    if scan_config and not args.ignore_calibration_scan_config:
        mapping = {
            "max_new_tokens": "max_new_tokens",
            "layer_window": "layer_window",
            "aggregate_layers": "aggregate_layers",
            "metric": "metric",
            "top_k": "top_k",
            "max_prompt_tokens": "max_prompt_tokens",
        }
        for source_key, arg_name in mapping.items():
            if source_key in scan_config and scan_config[source_key] is not None:
                setattr(args, arg_name, scan_config[source_key])
        applied_scan_config = True

    if args.gcs_threshold is None:
        threshold = _threshold_from_entry(entry, "gcs")
        if threshold is not None:
            args.gcs_threshold = float(threshold)
    if args.low_confidence_threshold is None:
        threshold = _threshold_from_entry(entry, "low_confidence")
        if threshold is not None:
            args.low_confidence_threshold = float(threshold)

    return {
        "path": str(decision_path.resolve()),
        "selection": args.calibration_selection,
        "applied_scan_config": applied_scan_config,
        "selected_run_name": entry.get("run_name"),
        "selection_metric": entry.get("selection_metric"),
        "selected_scan_config": scan_config,
        "derived_from_sweep_results": derived_from_sweep_results,
    }


def main() -> None:
    parser = build_parser()
    args = parse_args_with_config(parser)
    args.output_dir = resolve_output_dir(
        output_dir=args.output_dir,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        data_root=args.data_root,
        relative_subdir="formal_runs",
    )
    args.cache_dir, _ = prepare_runtime_dirs(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        data_root=args.data_root,
    )
    calibration_decision_info = _apply_calibration_decision(args)

    loaded = load_model_and_tokenizer(
        model_name=args.model,
        device_name=args.device,
        dtype_name=args.dtype,
        local_files_only=args.local_files_only,
        cache_dir=args.cache_dir,
    )
    dataset, label_summary, source_info = _resolve_dataset(args, loaded)
    selected_dataset = select_dataset_split(dataset, args.dataset_split)

    scan_config = ScanConfig(
        max_new_tokens=args.max_new_tokens,
        layer_window=parse_layer_window(args.layer_window),
        aggregate_layers=args.aggregate_layers,
        top_k=args.top_k,
        metric=args.metric,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    run_name = args.run_name or f"formal_run_{timestamp_string()}"
    _, summary, output_dir = run_probe_experiment(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        device=loaded.device,
        dataset=selected_dataset,
        config=scan_config,
        output_base_dir=Path(args.output_dir),
        run_name=run_name,
        save_plots=True,
        fixed_gcs_threshold=args.gcs_threshold,
        fixed_low_confidence_threshold=args.low_confidence_threshold,
        threshold_source=calibration_decision_info.get("path") if calibration_decision_info else None,
    )

    manifest = {
        "task": "run_formal_experiment",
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
        "calibration_decision": calibration_decision_info or None,
        "fixed_thresholds": {
            "gcs": args.gcs_threshold,
            "low_confidence": args.low_confidence_threshold,
        },
        "scan_config": {
            "max_new_tokens": args.max_new_tokens,
            "layer_window": args.layer_window,
            "aggregate_layers": args.aggregate_layers,
            "metric": args.metric,
            "top_k": args.top_k,
            "max_prompt_tokens": args.max_prompt_tokens,
        },
    }
    write_json(output_dir / "experiment_manifest.json", manifest)
    if args.prepared_dataset:
        write_json(output_dir / "prepared_dataset_reference.json", source_info)
    else:
        save_prepared_dataset_bundle(
            output_dir=output_dir,
            dataset=dataset,
            label_summary=label_summary,
            metadata={**manifest, "task": "embedded_prepared_dataset"},
        )

    print(f"Formal experiment outputs saved to: {output_dir}")
    print(json.dumps({"manifest": manifest, "label_summary": label_summary, "results": summary}, indent=2))


if __name__ == "__main__":
    main()
