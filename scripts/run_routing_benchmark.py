import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = str(ROOT / "outputs" / "routing_runs")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import (
    ScanConfig,
    add_config_argument,
    ensure_run_dir,
    generate_completion,
    judge_completion,
    load_model_and_tokenizer,
    load_prepared_dataset_bundle,
    parse_args_with_config,
    parse_layer_window,
    prepare_runtime_dirs,
    resolve_output_dir,
    select_dataset_split,
    write_json,
)
from adaptive_routing.deepseek_api import (
    call_deepseek_chat,
    estimate_usage_cost_usd,
    resolve_deepseek_base_url,
    resolve_deepseek_model,
)
from adaptive_routing.experiments import resolve_scan_prompt
from adaptive_routing.scanner import scan_prompt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Local-Only / DeepSeek-Only / Confidence-Routing / GCS-Routing / Hybrid-Routing on a prepared dataset."
    )
    add_config_argument(parser)
    parser.add_argument(
        "--mode",
        required=True,
        choices=["local_only", "deepseek_only", "confidence_routing", "gcs_routing", "hybrid_routing"],
        help="Which benchmark mode to run.",
    )
    parser.add_argument(
        "--prepared-dataset",
        required=True,
        help="Path to prepared_dataset_bundle.json or prepared_dataset.json.",
    )
    parser.add_argument(
        "--dataset-split",
        default="test",
        choices=["all", "calibration", "test"],
        help="Which prepared split to run.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of samples to evaluate.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used only when subsampling with --limit.",
    )
    parser.add_argument(
        "--calibration-decision",
        default=None,
        help="Path to calibration_decision.json. Required for routing modes.",
    )
    parser.add_argument(
        "--routing-selection",
        default=None,
        help=(
            "Optional selection key from calibration_decision.json. Defaults to "
            "selected_by_gcs_auc for gcs_routing, selected_by_low_confidence_auc for confidence_routing, "
            "and selected_by_hybrid_balanced_accuracy for hybrid_routing. Also supports the balanced-accuracy "
            "variants and selected_by_hybrid_auc."
        ),
    )
    parser.add_argument(
        "--route-threshold",
        type=float,
        default=None,
        help="Optional manual threshold override for the selected routing score.",
    )
    parser.add_argument(
        "--hybrid-alpha",
        type=float,
        default=None,
        help=(
            "Optional hybrid alpha override for hybrid_routing. When omitted, the script uses the alpha stored "
            "in the calibration decision and falls back to 0.5 if none is available."
        ),
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Local Hugging Face model name or path. Required for local and routing modes.",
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
        help="Optional data-disk root. When set, cache defaults to <data-root>/hf-cache and outputs default to <data-root>/outputs/routing_runs.",
    )
    parser.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache directory.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only read local model files or cache, without network requests.",
    )
    parser.add_argument(
        "--local-max-new-tokens",
        type=int,
        default=192,
        help="Max total new tokens for local completions.",
    )
    parser.add_argument(
        "--remote-prompt-field",
        default="scan_prompt",
        choices=["scan_prompt", "prompt", "original_prompt", "label_prompt"],
        help="Which prompt field to send to DeepSeek.",
    )
    parser.add_argument(
        "--deepseek-model",
        default=None,
        help="Remote DeepSeek model name. Defaults to DEEPSEEK_MODEL or deepseek-chat.",
    )
    parser.add_argument(
        "--deepseek-base-url",
        default=None,
        help="Remote DeepSeek base URL. Defaults to DEEPSEEK_BASE_URL or https://api.deepseek.com/v1.",
    )
    parser.add_argument(
        "--deepseek-api-key",
        default=None,
        help="Optional DeepSeek API key. Defaults to DEEPSEEK_API_KEY.",
    )
    parser.add_argument("--deepseek-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--deepseek-max-tokens", type=int, default=512)
    parser.add_argument("--deepseek-temperature", type=float, default=0.0)
    parser.add_argument(
        "--input-price-per-1m",
        type=float,
        default=0.0,
        help="Optional remote input token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--output-price-per-1m",
        type=float,
        default=0.0,
        help="Optional remote output token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Base directory for routing benchmark outputs.",
    )
    parser.add_argument("--run-name", default=None, help="Optional fixed output directory name.")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=20,
        help="Print progress every N samples. Use 0 to disable progress logs.",
    )
    return parser


def _mean(values: List[float]) -> float:
    return sum(values) / max(len(values), 1)


def _write_records_csv(records: List[Dict[str, object]], path: Path) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _load_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in: {path}")
    return payload



_SELECTION_COLUMNS = {
    "selected_by_gcs_auc": "gcs_auc",
    "selected_by_low_confidence_auc": "low_confidence_auc",
    "selected_by_gcs_balanced_accuracy": "gcs_threshold_balanced_accuracy",
    "selected_by_low_confidence_balanced_accuracy": "low_confidence_threshold_balanced_accuracy",
    "selected_by_hybrid_auc": "hybrid_auc",
    "selected_by_hybrid_balanced_accuracy": "hybrid_threshold_balanced_accuracy",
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


def _hybrid_selection_payload(row: dict, selection_metric: str) -> dict:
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


def _entry_from_sweep_row(row: dict, payload: dict, selection_key: str) -> dict:
    metric_key = _SELECTION_COLUMNS[selection_key]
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
        "selection_metric": metric_key,
        "run_name": row.get("run_name"),
        "run_dir": row.get("run_dir"),
        "scan_config": _scan_config_from_sweep_row(row, payload),
        "scores": scores,
        "fixed_thresholds": fixed_thresholds,
    }

    if metric_key in {"hybrid_auc", "hybrid_threshold_balanced_accuracy"}:
        hybrid_payload = _hybrid_selection_payload(row, metric_key)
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
    if metric_key.startswith("hybrid_"):
        available_values = [row.get(metric_key) for row in rows if row.get(metric_key) not in (None, "")]
        if not available_values:
            raise ValueError(
                "Sweep results do not include calibrated hybrid columns yet. "
                "Re-run scripts/run_formal_sweep.py with the updated code before using hybrid selections."
            )
    best_row = sorted(rows, key=lambda row: -float(row.get(metric_key) or 0.0))[0]
    return _entry_from_sweep_row(best_row, payload, selection_key), True


def _subsample_rows(rows: List[Dict[str, object]], limit: Optional[int], seed: int) -> List[Dict[str, object]]:
    if limit is None or limit >= len(rows):
        return list(rows)
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:limit]


def _resolve_remote_prompt(sample: Dict[str, object], field_name: str) -> str:
    if field_name == "scan_prompt":
        return resolve_scan_prompt(sample)
    value = sample.get(field_name)
    if value is None or not str(value).strip():
        raise ValueError(f"Sample {sample.get('id')} is missing remote prompt field: {field_name}")
    return str(value)


def _default_routing_selection_key(mode: str) -> Optional[str]:
    if mode == "gcs_routing":
        return "selected_by_gcs_auc"
    if mode == "confidence_routing":
        return "selected_by_low_confidence_auc"
    if mode == "hybrid_routing":
        return "selected_by_hybrid_balanced_accuracy"
    return None


def _routing_threshold_key(mode: str) -> Optional[str]:
    if mode == "gcs_routing":
        return "gcs"
    if mode == "confidence_routing":
        return "low_confidence"
    return None


def _low_confidence_from_scan(scan_metrics: Dict[str, float]) -> float:
    return 1.0 - float(scan_metrics["mean_token_probability"])


def _hybrid_score(
    scan_metrics: Dict[str, float],
    routing_config: Dict[str, object],
    alpha: float,
) -> float:
    gcs_threshold = float(routing_config["component_thresholds"]["gcs"])
    low_conf_threshold = float(routing_config["component_thresholds"]["low_confidence"])
    normalized_gcs = float(scan_metrics["gcs"]) / max(gcs_threshold, 1e-8)
    normalized_low_conf = _low_confidence_from_scan(scan_metrics) / max(low_conf_threshold, 1e-8)
    return float(alpha) * normalized_gcs + (1.0 - float(alpha)) * normalized_low_conf


def _score_from_scan(
    mode: str,
    scan_metrics: Dict[str, float],
    routing_config: Optional[Dict[str, object]] = None,
    hybrid_alpha: float = 0.5,
) -> float:
    if mode == "gcs_routing":
        return float(scan_metrics["gcs"])
    if mode == "confidence_routing":
        return _low_confidence_from_scan(scan_metrics)
    if mode == "hybrid_routing":
        if routing_config is None:
            raise ValueError("routing_config is required for hybrid_routing.")
        return _hybrid_score(scan_metrics, routing_config=routing_config, alpha=hybrid_alpha)
    raise ValueError(f"Unsupported routing mode: {mode}")


def _build_scan_config(scan_config_payload: Dict[str, object]) -> ScanConfig:
    return ScanConfig(
        max_new_tokens=int(scan_config_payload.get("max_new_tokens", 8)),
        layer_window=parse_layer_window(scan_config_payload.get("layer_window")),
        aggregate_layers=str(scan_config_payload.get("aggregate_layers", "mean")),
        metric=str(scan_config_payload.get("metric", "tail_ratio")),
        top_k=int(scan_config_payload.get("top_k", 2)),
        max_prompt_tokens=int(scan_config_payload.get("max_prompt_tokens", 256)),
    )


def _load_routing_config(args) -> Dict[str, object]:
    selection_key = args.routing_selection or _default_routing_selection_key(args.mode)
    if selection_key is None:
        return {}
    if not args.calibration_decision:
        raise ValueError("--calibration-decision is required for routing modes.")

    decision_path = Path(args.calibration_decision)
    payload = _load_json(decision_path)
    entry, derived_from_sweep_results = _load_selection_entry(
        decision_path,
        payload,
        selection_key,
    )

    fixed_thresholds = entry.get("fixed_thresholds", {}) if isinstance(entry.get("fixed_thresholds"), dict) else {}
    component_thresholds = {}
    for key in ["gcs", "low_confidence"]:
        threshold_entry = fixed_thresholds.get(key)
        if isinstance(threshold_entry, dict):
            value = threshold_entry.get("threshold")
        else:
            value = threshold_entry
        if value is not None:
            component_thresholds[key] = float(value)

    threshold_key = _routing_threshold_key(args.mode)
    threshold_source = "calibration_decision"
    if args.mode == "hybrid_routing":
        if "gcs" not in component_thresholds or "low_confidence" not in component_thresholds:
            raise ValueError(
                f"Calibration decision {selection_key} is missing component thresholds for hybrid_routing."
            )
        hybrid_threshold_entry = fixed_thresholds.get("hybrid")
        if isinstance(hybrid_threshold_entry, dict):
            threshold_value = hybrid_threshold_entry.get("threshold")
            entry_hybrid_alpha = hybrid_threshold_entry.get("alpha")
        else:
            threshold_value = hybrid_threshold_entry
            entry_hybrid_alpha = None
        if entry_hybrid_alpha is None:
            entry_hybrid_alpha = entry.get("hybrid_alpha")
        hybrid_alpha = float(args.hybrid_alpha) if args.hybrid_alpha is not None else (
            float(entry_hybrid_alpha) if entry_hybrid_alpha is not None else 0.5
        )
        if args.route_threshold is not None:
            threshold_value = args.route_threshold
            threshold_source = "manual_override"
        elif threshold_value is None:
            threshold_value = 1.0
            threshold_source = "default_normalized_threshold"
    else:
        hybrid_alpha = float(args.hybrid_alpha) if args.hybrid_alpha is not None else None
        threshold_entry = fixed_thresholds.get(threshold_key)
        if isinstance(threshold_entry, dict):
            threshold_value = threshold_entry.get("threshold")
        else:
            threshold_value = threshold_entry
        if args.route_threshold is not None:
            threshold_value = args.route_threshold
            threshold_source = "manual_override"
        if threshold_value is None:
            raise ValueError(
                f"Calibration decision {selection_key} is missing fixed threshold for {threshold_key}."
            )

    return {
        "selection_key": selection_key,
        "threshold_key": threshold_key if threshold_key is not None else "hybrid",
        "threshold": float(threshold_value),
        "threshold_source": threshold_source,
        "component_thresholds": component_thresholds,
        "hybrid_alpha": hybrid_alpha,
        "scan_config": _build_scan_config(entry.get("scan_config", {})),
        "entry": entry,
        "derived_from_sweep_results": derived_from_sweep_results,
    }


def _continue_local_answer(
    model,
    tokenizer,
    device,
    prompt: str,
    scan_token_ids: List[int],
    scan_text: str,
    local_max_new_tokens: int,
) -> Tuple[str, float]:
    remaining_tokens = max(int(local_max_new_tokens) - len(scan_token_ids), 0)
    started_at = time.perf_counter()
    tail_text = ""
    if remaining_tokens > 0:
        tail_text = generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=remaining_tokens,
            prefix_token_ids=scan_token_ids,
        )
    latency_ms = (time.perf_counter() - started_at) * 1000.0
    return scan_text + tail_text, latency_ms


def _generate_local_answer(model, tokenizer, device, prompt: str, max_new_tokens: int) -> Tuple[str, float]:
    started_at = time.perf_counter()
    answer_text = generate_completion(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_new_tokens=max_new_tokens,
    )
    latency_ms = (time.perf_counter() - started_at) * 1000.0
    return answer_text, latency_ms


def _run_single_sample(
    sample: Dict[str, object],
    args,
    local_runtime,
    routing_config: Dict[str, object],
    remote_model: Optional[str],
    remote_base_url: Optional[str],
) -> Dict[str, object]:
    local_prompt = resolve_scan_prompt(sample)
    remote_prompt = _resolve_remote_prompt(sample, args.remote_prompt_field)

    record: Dict[str, object] = {
        "id": sample.get("id"),
        "mode": args.mode,
        "split": sample.get("split"),
        "task_group": sample.get("task_group"),
        "answer_type": sample.get("answer_type", "number"),
        "expected_answer": sample.get("expected_answer"),
        "prompt": sample.get("prompt"),
        "scan_prompt": sample.get("scan_prompt"),
        "remote_prompt_field": args.remote_prompt_field,
        "local_precomputed_label": sample.get("label"),
        "local_precomputed_is_correct": sample.get("is_correct"),
        "route_score": None,
        "route_threshold": None,
        "answer_source": None,
        "scan_latency_ms": 0.0,
        "local_latency_ms": 0.0,
        "remote_latency_ms": 0.0,
        "total_latency_ms": 0.0,
        "remote_prompt_tokens": None,
        "remote_completion_tokens": None,
        "remote_total_tokens": None,
        "remote_cost_usd": 0.0,
        "gcs": None,
        "tail_ratio": None,
        "spectral_entropy": None,
        "mean_token_probability": None,
        "mean_token_surprisal": None,
        "low_confidence": None,
        "hybrid_alpha": None,
        "hybrid_gcs_component": None,
        "hybrid_low_confidence_component": None,
        "scan_text": None,
    }

    answer_text = ""
    scan_metrics: Dict[str, float] = {}

    if args.mode == "local_only":
        answer_text, local_latency_ms = _generate_local_answer(
            model=local_runtime["model"],
            tokenizer=local_runtime["tokenizer"],
            device=local_runtime["device"],
            prompt=local_prompt,
            max_new_tokens=args.local_max_new_tokens,
        )
        record["answer_source"] = "local"
        record["local_latency_ms"] = local_latency_ms
        record["total_latency_ms"] = local_latency_ms

    elif args.mode == "deepseek_only":
        response = call_deepseek_chat(
            prompt=remote_prompt,
            model=remote_model,
            api_key=args.deepseek_api_key,
            base_url=remote_base_url,
            timeout_seconds=args.deepseek_timeout_seconds,
            temperature=args.deepseek_temperature,
            max_tokens=args.deepseek_max_tokens,
        )
        answer_text = response.content
        record["answer_source"] = "remote"
        record["remote_latency_ms"] = response.latency_ms
        record["total_latency_ms"] = response.latency_ms
        record["remote_prompt_tokens"] = response.prompt_tokens
        record["remote_completion_tokens"] = response.completion_tokens
        record["remote_total_tokens"] = response.total_tokens
        record["remote_cost_usd"] = estimate_usage_cost_usd(
            response.prompt_tokens,
            response.completion_tokens,
            input_price_per_1m=args.input_price_per_1m,
            output_price_per_1m=args.output_price_per_1m,
        )

    else:
        scan_result = scan_prompt(
            model=local_runtime["model"],
            tokenizer=local_runtime["tokenizer"],
            prompt=local_prompt,
            config=routing_config["scan_config"],
            device=local_runtime["device"],
        )
        scan_metrics = dict(scan_result.metrics)
        record["scan_latency_ms"] = scan_result.latency_ms
        record["gcs"] = scan_metrics.get("gcs")
        record["tail_ratio"] = scan_metrics.get("tail_ratio")
        record["spectral_entropy"] = scan_metrics.get("spectral_entropy")
        record["mean_token_probability"] = scan_metrics.get("mean_token_probability")
        record["mean_token_surprisal"] = scan_metrics.get("mean_token_surprisal")
        record["low_confidence"] = _low_confidence_from_scan(scan_metrics)
        record["scan_text"] = scan_result.generated_text
        record["route_threshold"] = routing_config["threshold"]

        active_hybrid_alpha = routing_config.get("hybrid_alpha") if routing_config else None
        if active_hybrid_alpha is None:
            active_hybrid_alpha = args.hybrid_alpha if args.hybrid_alpha is not None else 0.5

        route_score = _score_from_scan(
            args.mode,
            scan_metrics,
            routing_config=routing_config,
            hybrid_alpha=active_hybrid_alpha,
        )
        should_route_remote = route_score >= routing_config["threshold"]
        record["route_score"] = route_score
        if args.mode == "hybrid_routing":
            record["hybrid_alpha"] = active_hybrid_alpha
            record["hybrid_gcs_component"] = float(scan_metrics["gcs"]) / max(
                float(routing_config["component_thresholds"]["gcs"]),
                1e-8,
            )
            record["hybrid_low_confidence_component"] = record["low_confidence"] / max(
                float(routing_config["component_thresholds"]["low_confidence"]),
                1e-8,
            )

        if should_route_remote:
            response = call_deepseek_chat(
                prompt=remote_prompt,
                model=remote_model,
                api_key=args.deepseek_api_key,
                base_url=remote_base_url,
                timeout_seconds=args.deepseek_timeout_seconds,
                temperature=args.deepseek_temperature,
                max_tokens=args.deepseek_max_tokens,
            )
            answer_text = response.content
            record["answer_source"] = "remote"
            record["remote_latency_ms"] = response.latency_ms
            record["remote_prompt_tokens"] = response.prompt_tokens
            record["remote_completion_tokens"] = response.completion_tokens
            record["remote_total_tokens"] = response.total_tokens
            record["remote_cost_usd"] = estimate_usage_cost_usd(
                response.prompt_tokens,
                response.completion_tokens,
                input_price_per_1m=args.input_price_per_1m,
                output_price_per_1m=args.output_price_per_1m,
            )
        else:
            answer_text, local_latency_ms = _continue_local_answer(
                model=local_runtime["model"],
                tokenizer=local_runtime["tokenizer"],
                device=local_runtime["device"],
                prompt=local_prompt,
                scan_token_ids=scan_result.generated_token_ids,
                scan_text=scan_result.generated_text,
                local_max_new_tokens=args.local_max_new_tokens,
            )
            record["answer_source"] = "local"
            record["local_latency_ms"] = local_latency_ms

        record["total_latency_ms"] = (
            float(record["scan_latency_ms"])
            + float(record["local_latency_ms"])
            + float(record["remote_latency_ms"])
        )

    judgement = judge_completion(
        answer_text=answer_text,
        expected_answer=str(sample.get("expected_answer", "")),
        answer_type=str(sample.get("answer_type", "number")),
        tolerance=float(sample["tolerance"]) if sample.get("tolerance") is not None else None,
    )
    record.update(judgement)
    return record


def _summarize_records(
    records: List[Dict[str, object]],
    mode: str,
    routing_config: Dict[str, object],
) -> Dict[str, object]:
    total = len(records)
    correct = sum(bool(row.get("is_correct")) for row in records)
    incorrect = total - correct
    remote_rows = [row for row in records if row.get("answer_source") == "remote"]
    local_rows = [row for row in records if row.get("answer_source") == "local"]

    summary: Dict[str, object] = {
        "mode": mode,
        "overall": {
            "samples": total,
            "correct": correct,
            "incorrect": incorrect,
            "accuracy": correct / total if total else 0.0,
        },
        "routing": {
            "remote_calls": len(remote_rows),
            "local_completions": len(local_rows),
            "route_rate": len(remote_rows) / total if total else 0.0,
        },
        "latency_ms": {
            "scan_mean": _mean([float(row.get("scan_latency_ms", 0.0)) for row in records]),
            "local_mean": _mean([float(row.get("local_latency_ms", 0.0)) for row in records]),
            "remote_mean": _mean([float(row.get("remote_latency_ms", 0.0)) for row in records]),
            "total_mean": _mean([float(row.get("total_latency_ms", 0.0)) for row in records]),
        },
        "remote_usage": {
            "calls": len(remote_rows),
            "prompt_tokens": sum(int(row.get("remote_prompt_tokens") or 0) for row in remote_rows),
            "completion_tokens": sum(int(row.get("remote_completion_tokens") or 0) for row in remote_rows),
            "total_tokens": sum(int(row.get("remote_total_tokens") or 0) for row in remote_rows),
            "cost_usd": sum(float(row.get("remote_cost_usd") or 0.0) for row in remote_rows),
        },
        "by_source": {},
    }

    if routing_config:
        summary["routing_config"] = {
            "selection_key": routing_config.get("selection_key"),
            "threshold_key": routing_config.get("threshold_key"),
            "threshold": routing_config.get("threshold"),
            "threshold_source": routing_config.get("threshold_source"),
            "derived_from_sweep_results": routing_config.get("derived_from_sweep_results"),
            "hybrid_alpha": routing_config.get("hybrid_alpha"),
            "component_thresholds": routing_config.get("component_thresholds"),
            "scan_config": {
                "max_new_tokens": routing_config["scan_config"].max_new_tokens,
                "layer_window": list(routing_config["scan_config"].layer_window) if routing_config["scan_config"].layer_window is not None else None,
                "aggregate_layers": routing_config["scan_config"].aggregate_layers,
                "metric": routing_config["scan_config"].metric,
                "top_k": routing_config["scan_config"].top_k,
                "max_prompt_tokens": routing_config["scan_config"].max_prompt_tokens,
            },
            "selected_run_name": routing_config.get("entry", {}).get("run_name"),
        }

    for source_name, rows in [("local", local_rows), ("remote", remote_rows)]:
        if not rows:
            continue
        row_correct = sum(bool(row.get("is_correct")) for row in rows)
        summary["by_source"][source_name] = {
            "samples": len(rows),
            "accuracy": row_correct / len(rows),
            "latency_ms_mean": _mean([float(row.get("total_latency_ms", 0.0)) for row in rows]),
        }

    reference_flags = [row.get("local_precomputed_is_correct") for row in records if row.get("local_precomputed_is_correct") is not None]
    if reference_flags:
        local_correct_rows = [row for row in records if row.get("local_precomputed_is_correct") is True]
        local_incorrect_rows = [row for row in records if row.get("local_precomputed_is_correct") is False]
        summary["reference_local"] = {
            "samples": len(reference_flags),
            "accuracy": sum(bool(flag) for flag in reference_flags) / len(reference_flags),
        }
        if local_correct_rows:
            summary["routing"]["route_rate_on_local_correct"] = sum(
                row.get("answer_source") == "remote" for row in local_correct_rows
            ) / len(local_correct_rows)
        if local_incorrect_rows:
            summary["routing"]["route_rate_on_local_incorrect"] = sum(
                row.get("answer_source") == "remote" for row in local_incorrect_rows
            ) / len(local_incorrect_rows)

    if remote_rows:
        total_cost = float(summary["remote_usage"]["cost_usd"])
        summary["remote_usage"]["mean_cost_per_sample_usd"] = total_cost / total if total else 0.0
        summary["remote_usage"]["mean_cost_per_remote_call_usd"] = total_cost / len(remote_rows)

    return summary


def main() -> None:
    parser = build_parser()
    args = parse_args_with_config(parser)

    if args.mode in {"gcs_routing", "confidence_routing", "hybrid_routing"} and not args.calibration_decision:
        raise ValueError("Routing modes require --calibration-decision.")

    if args.mode in {"deepseek_only", "gcs_routing", "confidence_routing", "hybrid_routing"}:
        remote_model = resolve_deepseek_model(model=args.deepseek_model)
        remote_base_url = resolve_deepseek_base_url(base_url=args.deepseek_base_url)
    else:
        remote_model = None
        remote_base_url = None

    args.cache_dir, _ = prepare_runtime_dirs(
        cache_dir=args.cache_dir,
        output_dir=None,
        data_root=args.data_root,
    )
    resolved_output_dir = resolve_output_dir(
        args.output_dir,
        DEFAULT_OUTPUT_DIR,
        data_root=args.data_root,
        relative_subdir="routing_runs",
    )
    output_base_dir = Path(resolved_output_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    dataset, label_summary, metadata = load_prepared_dataset_bundle(Path(args.prepared_dataset))
    selected_dataset = select_dataset_split(dataset, args.dataset_split)
    selected_dataset = _subsample_rows(selected_dataset, args.limit, args.seed)

    local_runtime = None
    if args.mode in {"local_only", "gcs_routing", "confidence_routing", "hybrid_routing"}:
        loaded = load_model_and_tokenizer(
            model_name=args.model,
            device_name=args.device,
            dtype_name=args.dtype,
            local_files_only=args.local_files_only,
            cache_dir=args.cache_dir,
        )
        local_runtime = {
            "model": loaded.model,
            "tokenizer": loaded.tokenizer,
            "device": loaded.device,
            "dtype": str(loaded.dtype),
        }

    routing_config = _load_routing_config(args)

    output_dir = ensure_run_dir(output_base_dir, prefix="routing", run_name=args.run_name)
    manifest: Dict[str, object] = {
        "task": "run_routing_benchmark",
        "mode": args.mode,
        "prepared_dataset_path": str(Path(args.prepared_dataset).resolve()),
        "prepared_metadata": metadata,
        "label_summary": label_summary,
        "dataset_split": args.dataset_split,
        "selected_samples": len(selected_dataset),
        "limit": args.limit,
        "subset_seed": args.seed,
        "local_model": args.model if local_runtime is not None else None,
        "device": args.device if local_runtime is not None else None,
        "dtype": args.dtype if local_runtime is not None else None,
        "remote_model": remote_model,
        "remote_base_url": remote_base_url,
        "remote_prompt_field": args.remote_prompt_field,
        "local_max_new_tokens": args.local_max_new_tokens,
        "deepseek_max_tokens": args.deepseek_max_tokens,
        "deepseek_temperature": args.deepseek_temperature,
        "input_price_per_1m": args.input_price_per_1m,
        "output_price_per_1m": args.output_price_per_1m,
        "routing_config": None,
    }
    if routing_config:
        manifest["routing_config"] = {
            "selection_key": routing_config["selection_key"],
            "threshold_key": routing_config["threshold_key"],
            "threshold": routing_config["threshold"],
            "threshold_source": routing_config.get("threshold_source"),
            "hybrid_alpha": routing_config.get("hybrid_alpha"),
            "component_thresholds": routing_config.get("component_thresholds"),
            "selected_run_name": routing_config["entry"].get("run_name"),
            "scan_config": routing_config["entry"].get("scan_config"),
            "calibration_decision_path": str(Path(args.calibration_decision).resolve()),
            "derived_from_sweep_results": routing_config.get("derived_from_sweep_results"),
        }

    write_json(output_dir / "routing_manifest.json", manifest)

    records: List[Dict[str, object]] = []
    total = len(selected_dataset)
    for index, sample in enumerate(selected_dataset, start=1):
        record = _run_single_sample(
            sample=sample,
            args=args,
            local_runtime=local_runtime,
            routing_config=routing_config,
            remote_model=remote_model,
            remote_base_url=remote_base_url,
        )
        records.append(record)
        if args.progress_every and index % args.progress_every == 0:
            print(f"[{index}/{total}] completed")

    summary = _summarize_records(records, mode=args.mode, routing_config=routing_config)
    _write_records_csv(records, output_dir / "routing_records.csv")
    write_json(output_dir / "summary.json", summary)

    print(f"Routing benchmark outputs saved to: {output_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
