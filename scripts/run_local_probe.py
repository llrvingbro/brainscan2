import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import (
    ScanConfig,
    load_model_and_tokenizer,
    load_probe_dataset,
    materialize_dataset_labels,
    parse_layer_window,
    run_probe_experiment,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a local probe experiment for hidden-state geometry routing."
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
        help="Auto uses fp16 on CUDA and fp32 on CPU.",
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
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--answer-max-new-tokens",
        type=int,
        default=64,
        help="Max new tokens used when auto-judging objective tasks.",
    )
    parser.add_argument(
        "--layer-window",
        default="auto",
        help="Use auto or an interval like 8:12.",
    )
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
        default=str(ROOT / "outputs"),
        help="Base directory for experiment outputs.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dataset = load_probe_dataset(Path(args.dataset))
    scan_config = ScanConfig(
        max_new_tokens=args.max_new_tokens,
        layer_window=parse_layer_window(args.layer_window),
        aggregate_layers=args.aggregate_layers,
        top_k=args.top_k,
        metric=args.metric,
        max_prompt_tokens=args.max_prompt_tokens,
    )

    loaded = load_model_and_tokenizer(
        model_name=args.model,
        device_name=args.device,
        dtype_name=args.dtype,
        local_files_only=args.local_files_only,
        cache_dir=args.cache_dir,
    )

    prepared_dataset, label_summary = materialize_dataset_labels(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        device=loaded.device,
        dataset=dataset,
        answer_max_new_tokens=args.answer_max_new_tokens,
    )
    records, summary, output_dir = run_probe_experiment(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        device=loaded.device,
        dataset=prepared_dataset,
        config=scan_config,
        output_base_dir=Path(args.output_dir),
    )

    print(f"Model: {args.model}")
    print(f"Device: {loaded.device} | dtype: {loaded.dtype}")
    print(f"Samples: {len(records)}")
    print(f"Outputs saved to: {output_dir}")
    print(json.dumps({"label_prep": label_summary, "results": summary}, indent=2))


if __name__ == "__main__":
    main()
