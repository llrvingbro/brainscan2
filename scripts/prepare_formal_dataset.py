import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = str(ROOT / "outputs" / "formal_prepared")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import (
    add_config_argument,
    ensure_run_dir,
    load_formal_dataset,
    load_model_and_tokenizer,
    materialize_dataset_labels,
    parse_args_with_config,
    prepare_runtime_dirs,
    resolve_output_dir,
    save_prepared_dataset_bundle,
    summarize_dataset_splits,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and cache a judged dataset bundle for formal routing experiments."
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
        "--dataset-loader",
        default="json",
        choices=["json", "gsm8k"],
        help="Load a local JSON/JSONL dataset or the GSM8K benchmark via Hugging Face datasets.",
    )
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "data" / "local_objective_tasks.json"),
        help="Path to a JSON/JSONL dataset. Used when --dataset-loader=json.",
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
        "--calibration-ratio",
        type=float,
        default=0.5,
        help="Random calibration split ratio for local JSON datasets without an explicit split.",
    )
    parser.add_argument("--calibration-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument(
        "--calibration-limit",
        type=int,
        default=None,
        help="Optional cap for GSM8K calibration rows sampled from the official train split.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=None,
        help="Optional cap for GSM8K test rows sampled from the official validation/test split.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--answer-max-new-tokens",
        type=int,
        default=96,
        help="Max new tokens used when auto-judging objective tasks.",
    )
    parser.add_argument(
        "--scan-prompt-mode",
        default="judging",
        choices=["original", "judging", "cot"],
        help="Prompt stored as scan_prompt in the prepared bundle. Use cot to scan step-by-step reasoning.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Base directory for prepared dataset outputs. Defaults to the repo outputs dir, or <data-root>/outputs/formal_prepared when --data-root is set.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional fixed output directory name.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parse_args_with_config(parser)
    args.output_dir = resolve_output_dir(
        output_dir=args.output_dir,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        data_root=args.data_root,
        relative_subdir="formal_prepared",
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

    split_counts = summarize_dataset_splits(prepared_dataset)
    output_dir = ensure_run_dir(Path(args.output_dir), "prepared_dataset", run_name=args.run_name)
    manifest = {
        "task": "prepare_formal_dataset",
        "config_path": str(Path(args.config).resolve()) if args.config else None,
        "model": args.model,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype),
        "data_root": args.data_root,
        "dataset_source": dataset_source,
        "answer_max_new_tokens": args.answer_max_new_tokens,
        "scan_prompt_mode": args.scan_prompt_mode,
        "local_files_only": bool(args.local_files_only),
        "cache_dir": args.cache_dir,
        "seed": args.seed,
        "prepared_split_counts": split_counts,
    }
    bundle_path = save_prepared_dataset_bundle(
        output_dir=output_dir,
        dataset=prepared_dataset,
        label_summary=label_summary,
        metadata=manifest,
    )
    write_json(output_dir / "raw_dataset_reference.json", dataset_source)

    print(f"Prepared dataset saved to: {bundle_path}")
    print(json.dumps({"manifest": manifest, "label_summary": label_summary}, indent=2))


if __name__ == "__main__":
    main()
