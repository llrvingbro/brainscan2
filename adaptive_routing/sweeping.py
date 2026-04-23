
import json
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


def _median(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _binary_auc(positive_scores: List[float], negative_scores: List[float]) -> float:
    if not positive_scores or not negative_scores:
        return 0.5
    wins = 0.0
    for positive in positive_scores:
        for negative in negative_scores:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positive_scores) * len(negative_scores))


def _threshold_stats(
    positive_scores: List[float],
    negative_scores: List[float],
    threshold: float,
) -> Dict[str, float]:
    tp = sum(score >= threshold for score in positive_scores)
    fn = len(positive_scores) - tp
    fp = sum(score >= threshold for score in negative_scores)
    tn = len(negative_scores) - fp
    total = len(positive_scores) + len(negative_scores)
    positive_recall = tp / len(positive_scores) if positive_scores else 0.0
    negative_recall = tn / len(negative_scores) if negative_scores else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / total if total else 0.0,
        "positive_recall": positive_recall,
        "negative_recall": negative_recall,
        "balanced_accuracy": 0.5 * (positive_recall + negative_recall),
    }


def _build_hybrid_candidates(
    records: List[Dict[str, object]],
    pairwise: Dict[str, object],
    hybrid_alphas: Optional[List[float]],
) -> List[Dict[str, float]]:
    if not hybrid_alphas:
        return []

    positive_label = pairwise.get("positive_label")
    negative_label = pairwise.get("negative_label")
    gcs_threshold = pairwise.get("suggested_threshold")
    low_conf_threshold = pairwise.get("suggested_low_confidence_threshold")
    if (
        positive_label is None
        or negative_label is None
        or gcs_threshold in (None, "")
        or low_conf_threshold in (None, "")
    ):
        return []

    positive_rows = [row for row in records if str(row.get("label")) == str(positive_label)]
    negative_rows = [row for row in records if str(row.get("label")) == str(negative_label)]
    if not positive_rows or not negative_rows:
        return []

    gcs_threshold = max(float(gcs_threshold), 1e-8)
    low_conf_threshold = max(float(low_conf_threshold), 1e-8)

    def hybrid_score(row: Dict[str, object], alpha: float) -> float:
        low_confidence = 1.0 - float(row["mean_token_probability"])
        normalized_gcs = float(row["gcs"]) / gcs_threshold
        normalized_low_conf = low_confidence / low_conf_threshold
        return alpha * normalized_gcs + (1.0 - alpha) * normalized_low_conf

    candidates: List[Dict[str, float]] = []
    for alpha in hybrid_alphas:
        alpha = float(alpha)
        positive_scores = [hybrid_score(row, alpha) for row in positive_rows]
        negative_scores = [hybrid_score(row, alpha) for row in negative_rows]
        threshold = 0.5 * (_median(positive_scores) + _median(negative_scores))
        stats = _threshold_stats(positive_scores, negative_scores, threshold)
        candidates.append(
            {
                "hybrid_alpha": alpha,
                "hybrid_auc": _binary_auc(positive_scores, negative_scores),
                "suggested_hybrid_threshold": threshold,
                "hybrid_threshold_accuracy": stats["accuracy"],
                "hybrid_threshold_balanced_accuracy": stats["balanced_accuracy"],
            }
        )

    candidates.sort(
        key=lambda candidate: (
            -float(candidate.get("hybrid_auc") or 0.0),
            -float(candidate.get("hybrid_threshold_balanced_accuracy") or 0.0),
            abs(float(candidate.get("hybrid_alpha") or 0.0) - 0.5),
        )
    )
    return candidates


def _best_hybrid_candidate(
    candidates: List[Dict[str, float]],
    metric_key: str,
) -> Optional[Dict[str, float]]:
    if not candidates:
        return None
    if metric_key == "hybrid_auc":
        return max(
            candidates,
            key=lambda candidate: (
                float(candidate.get("hybrid_auc") or 0.0),
                float(candidate.get("hybrid_threshold_balanced_accuracy") or 0.0),
                -abs(float(candidate.get("hybrid_alpha") or 0.0) - 0.5),
            ),
        )
    return max(
        candidates,
        key=lambda candidate: (
            float(candidate.get("hybrid_threshold_balanced_accuracy") or 0.0),
            float(candidate.get("hybrid_auc") or 0.0),
            -abs(float(candidate.get("hybrid_alpha") or 0.0) - 0.5),
        ),
    )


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
    hybrid_alphas: Optional[List[float]] = None,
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
        records, summary, run_dir = run_probe_experiment(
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
            "hybrid_alpha_for_auc": None,
            "hybrid_auc": None,
            "suggested_hybrid_threshold_for_auc": None,
            "hybrid_threshold_accuracy_for_auc": None,
            "hybrid_threshold_balanced_accuracy_for_auc": None,
            "hybrid_alpha_for_balanced_accuracy": None,
            "hybrid_auc_for_balanced_accuracy": None,
            "suggested_hybrid_threshold_for_balanced_accuracy": None,
            "hybrid_threshold_accuracy": None,
            "hybrid_threshold_balanced_accuracy": None,
            "hybrid_candidates_json": "",
            "model_accuracy": summary.get("overall", {}).get("model_accuracy"),
            "positive_label": pairwise.get("positive_label"),
            "negative_label": pairwise.get("negative_label"),
            "run_dir": str(run_dir),
        }

        hybrid_candidates = _build_hybrid_candidates(records, pairwise, hybrid_alphas)
        if hybrid_candidates:
            best_hybrid_auc = _best_hybrid_candidate(hybrid_candidates, "hybrid_auc")
            best_hybrid_balanced = _best_hybrid_candidate(
                hybrid_candidates,
                "hybrid_threshold_balanced_accuracy",
            )
            row.update(
                {
                    "hybrid_alpha_for_auc": best_hybrid_auc["hybrid_alpha"],
                    "hybrid_auc": best_hybrid_auc["hybrid_auc"],
                    "suggested_hybrid_threshold_for_auc": best_hybrid_auc["suggested_hybrid_threshold"],
                    "hybrid_threshold_accuracy_for_auc": best_hybrid_auc["hybrid_threshold_accuracy"],
                    "hybrid_threshold_balanced_accuracy_for_auc": best_hybrid_auc[
                        "hybrid_threshold_balanced_accuracy"
                    ],
                    "hybrid_alpha_for_balanced_accuracy": best_hybrid_balanced["hybrid_alpha"],
                    "hybrid_auc_for_balanced_accuracy": best_hybrid_balanced["hybrid_auc"],
                    "suggested_hybrid_threshold_for_balanced_accuracy": best_hybrid_balanced[
                        "suggested_hybrid_threshold"
                    ],
                    "hybrid_threshold_accuracy": best_hybrid_balanced["hybrid_threshold_accuracy"],
                    "hybrid_threshold_balanced_accuracy": best_hybrid_balanced[
                        "hybrid_threshold_balanced_accuracy"
                    ],
                    "hybrid_candidates_json": json.dumps(hybrid_candidates),
                }
            )

        sweep_rows.append(row)

    sweep_rows.sort(
        key=lambda row: (
            1.0 if row["gcs_auc"] is None else -float(row["gcs_auc"]),
            1.0 if row["gcs_mean_gap"] is None else -float(row["gcs_mean_gap"]),
        )
    )
    return sweep_rows
