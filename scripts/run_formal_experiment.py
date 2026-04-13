import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
        default=str(ROOT / "outputs" / "formal_runs"),
        help="Base directory for formal experiment outputs.",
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
    )

    manifest = {
        "task": "run_formal_experiment",
        "config_path": str(Path(args.config).resolve()) if args.config else None,
        "model": args.model,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype),
        "local_files_only": bool(args.local_files_only),
        "cache_dir": args.cache_dir,
        "dataset_source": source_info,
        "dataset_split": args.dataset_split,
        "selected_split_counts": summarize_dataset_splits(selected_dataset),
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

