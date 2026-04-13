import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
        default=str(ROOT / "outputs" / "formal_sweeps"),
        help="Base directory for formal sweep outputs.",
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
    )
    source_info = {
        "mode": "auto_prepared",
        "dataset_source": dataset_source,
        "answer_max_new_tokens": args.answer_max_new_tokens,
    }
    return prepared_dataset, label_summary, source_info


def _write_csv(rows, path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = build_parser()
    args = parse_args_with_config(parser)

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
    )
    _write_csv(sweep_rows, output_root / "sweep_results.csv")

    manifest = {
        "task": "run_formal_sweep",
        "config_path": str(Path(args.config).resolve()) if args.config else None,
        "model": args.model,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype),
        "local_files_only": bool(args.local_files_only),
        "cache_dir": args.cache_dir,
        "dataset_source": source_info,
        "dataset_split": args.dataset_split,
        "selected_split_counts": summarize_dataset_splits(selected_dataset),
        "scan_tokens_list": scan_tokens_list,
        "metrics": metrics,
        "layer_windows": [window_to_text(window) for window in windows],
        "aggregate_layers": args.aggregate_layers,
        "top_k": args.top_k,
        "max_prompt_tokens": args.max_prompt_tokens,
    }
    summary_payload = {
        "manifest": manifest,
        "label_prep": label_summary,
        "best_by_gcs_auc": sweep_rows[:5],
    }
    write_json(output_root / "sweep_manifest.json", manifest)
    write_json(output_root / "sweep_summary.json", summary_payload)

    print(f"Formal sweep outputs saved to: {output_root}")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()

