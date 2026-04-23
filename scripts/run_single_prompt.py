import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import (
    ScanConfig,
    generate_completion,
    load_model_and_tokenizer,
    parse_layer_window,
    prepare_runtime_dirs,
    scan_prompt,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one early-scan pass and optionally continue local generation."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model name or local model path.",
    )
    parser.add_argument("--prompt", required=True, help="User prompt to inspect.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional data-disk root. When set, the default cache becomes <data-root>/hf-cache.",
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
    parser.add_argument("--scan-tokens", type=int, default=8)
    parser.add_argument(
        "--layer-window",
        default="auto",
        help="Use auto or an interval like 8:12.",
    )
    parser.add_argument(
        "--metric",
        default="tail_ratio",
        choices=["tail_ratio", "spectral_entropy"],
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--local-max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--generate-after-scan",
        action="store_true",
        help="Continue local generation when no threshold is provided.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.cache_dir, _ = prepare_runtime_dirs(
        cache_dir=args.cache_dir,
        output_dir=None,
        data_root=args.data_root,
    )

    loaded = load_model_and_tokenizer(
        model_name=args.model,
        device_name=args.device,
        dtype_name=args.dtype,
        local_files_only=args.local_files_only,
        cache_dir=args.cache_dir,
    )
    scan_config = ScanConfig(
        max_new_tokens=args.scan_tokens,
        layer_window=parse_layer_window(args.layer_window),
        metric=args.metric,
        top_k=args.top_k,
    )
    result = scan_prompt(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        prompt=args.prompt,
        config=scan_config,
        device=loaded.device,
    )

    report = {
        "selected_layers": result.selected_layers,
        "scan_text": result.generated_text,
        "metrics": result.metrics,
        "latency_ms": result.latency_ms,
    }
    print(json.dumps(report, indent=2))

    should_continue = args.generate_after_scan and args.threshold is None
    if args.threshold is not None:
        should_continue = result.metrics["gcs"] < args.threshold
        if should_continue:
            print(f"Decision: local_continue (gcs={result.metrics['gcs']:.4f} < {args.threshold:.4f})")
        else:
            print(f"Decision: abort_local_and_route_remote (gcs={result.metrics['gcs']:.4f} >= {args.threshold:.4f})")

    if should_continue:
        tail_text = generate_completion(
            model=loaded.model,
            tokenizer=loaded.tokenizer,
            prompt=args.prompt,
            device=loaded.device,
            max_new_tokens=args.local_max_new_tokens,
            prefix_token_ids=result.generated_token_ids,
        )
        print("Local answer:")
        print(result.generated_text + tail_text)


if __name__ == "__main__":
    main()
