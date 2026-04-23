import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if "MPLCONFIGDIR" not in os.environ:
    data_root = os.environ.get("ADAPTIVE_ROUTING_DATA_ROOT")
    if data_root:
        mpl_config_dir = Path(data_root).expanduser() / "matplotlib"
    else:
        mpl_config_dir = Path("/tmp") / "adaptive-routing-matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ScanConfig
from .evaluation import judge_completion
from .scanner import generate_completion, scan_prompt

_OPTIONAL_SAMPLE_FIELDS = [
    "original_prompt",
    "scan_prompt",
    "scan_prompt_mode",
    "label_prompt",
    "expected_answer",
    "predicted_answer",
    "answer_type",
    "task_group",
    "judge_reason",
    "model_answer",
    "cleaned_model_answer",
    "is_correct",
    "split",
    "source_dataset",
    "source_config",
    "source_split",
    "official_solution",
]

_SCAN_PROMPT_MODES = {"original", "judging", "cot"}


def load_probe_dataset(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        dataset = json.load(handle)

    if not isinstance(dataset, list):
        raise ValueError("Probe dataset must be a JSON list.")

    normalized: List[Dict[str, object]] = []
    for index, item in enumerate(dataset):
        if "prompt" not in item:
            raise ValueError("Each probe item must contain 'prompt'.")
        if "label" not in item and "expected_answer" not in item:
            raise ValueError(
                "Each probe item must contain either 'label' or 'expected_answer'."
            )

        normalized_item: Dict[str, object] = {
            "id": item.get("id", f"sample_{index:03d}"),
            "prompt": item["prompt"],
        }
        for key in [
            "label",
            "expected_answer",
            "answer_type",
            "tolerance",
            "task_group",
            "split",
            "source_dataset",
            "source_config",
            "source_split",
            "official_solution",
        ]:
            if key in item:
                normalized_item[key] = item[key]
        normalized.append(normalized_item)
    return normalized


def build_judging_prompt(prompt: str, answer_type: str = "number") -> str:
    if (answer_type or "number").strip().lower() == "number":
        suffix = (
            "\nFollow the instruction strictly. Solve the problem and output only the final numeric answer. "
            "Do not repeat the question. Do not add explanation."
        )
    else:
        suffix = (
            "\nFollow the instruction strictly. Output only the final answer on a single line. "
            "Do not repeat the question. Do not add explanation."
        )
    return f"{prompt.strip()}{suffix}"


def build_cot_prompt(prompt: str, answer_type: str = "number") -> str:
    if (answer_type or "number").strip().lower() == "number":
        suffix = (
            "\nSolve the problem step by step. End your answer with a final line exactly like: "
            "Final answer: <number>."
        )
    else:
        suffix = (
            "\nSolve the problem step by step. End your answer with a final line exactly like: "
            "Final answer: <answer>."
        )
    return f"{prompt.strip()}{suffix}"


def build_prompt_for_mode(
    prompt: str,
    answer_type: str = "number",
    scan_prompt_mode: str = "judging",
) -> str:
    normalized = _normalize_scan_prompt_mode(scan_prompt_mode)
    if normalized == "judging":
        return build_judging_prompt(prompt, answer_type=answer_type)
    if normalized == "cot":
        return build_cot_prompt(prompt, answer_type=answer_type)
    return prompt.strip()


def _normalize_scan_prompt_mode(scan_prompt_mode: str) -> str:
    normalized = (scan_prompt_mode or "judging").strip().lower()
    if normalized not in _SCAN_PROMPT_MODES:
        available = ", ".join(sorted(_SCAN_PROMPT_MODES))
        raise ValueError(
            f"Unsupported scan prompt mode: {scan_prompt_mode}. Use one of: {available}."
        )
    return normalized


def resolve_scan_prompt(sample: Dict[str, object]) -> str:
    scan_prompt_value = sample.get("scan_prompt")
    if scan_prompt_value is not None and str(scan_prompt_value).strip():
        return str(scan_prompt_value)
    return str(sample["prompt"])


def materialize_dataset_labels(
    model,
    tokenizer,
    device,
    dataset: List[Dict[str, object]],
    answer_max_new_tokens: int = 96,
    scan_prompt_mode: str = "judging",
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    prepared: List[Dict[str, object]] = []
    judged_samples = 0
    correct_count = 0
    incorrect_count = 0
    split_counts: Dict[str, int] = defaultdict(int)
    normalized_scan_prompt_mode = _normalize_scan_prompt_mode(scan_prompt_mode)

    for sample in dataset:
        enriched = dict(sample)
        original_prompt = str(sample["prompt"])
        enriched.setdefault("original_prompt", original_prompt)
        split_name = str(sample.get("split", "")).strip().lower()
        if split_name:
            split_counts[split_name] += 1
        answer_prompt = build_prompt_for_mode(
            original_prompt,
            answer_type=str(sample.get("answer_type", "number")),
            scan_prompt_mode=normalized_scan_prompt_mode,
        )
        if sample.get("expected_answer") is not None:
            judged_samples += 1
            enriched["label_prompt"] = answer_prompt
            answer_text = generate_completion(
                model=model,
                tokenizer=tokenizer,
                prompt=answer_prompt,
                device=device,
                max_new_tokens=answer_max_new_tokens,
            )
            judgement = judge_completion(
                answer_text=answer_text,
                expected_answer=str(sample["expected_answer"]),
                answer_type=str(sample.get("answer_type", "number")),
                tolerance=float(sample["tolerance"]) if sample.get("tolerance") is not None else None,
            )
            enriched.update(judgement)
            enriched["label"] = "correct" if judgement["is_correct"] else "incorrect"
            if judgement["is_correct"]:
                correct_count += 1
            else:
                incorrect_count += 1
        if "scan_prompt" not in enriched or not str(enriched["scan_prompt"]).strip():
            enriched["scan_prompt"] = answer_prompt
        enriched["scan_prompt_mode"] = normalized_scan_prompt_mode
        prepared.append(enriched)

    summary = {
        "samples": len(dataset),
        "judged_samples": judged_samples,
        "correct": correct_count,
        "incorrect": incorrect_count,
        "label_mode": "auto_judge" if judged_samples else "provided",
        "model_accuracy": correct_count / judged_samples if judged_samples else None,
        "scan_prompt_mode": normalized_scan_prompt_mode,
    }
    if split_counts:
        summary["dataset_splits"] = dict(sorted(split_counts.items()))
    return prepared, summary


def _make_output_dir(base_dir: Path, run_name: Optional[str] = None) -> Path:
    if run_name:
        output_dir = base_dir / run_name
        output_dir.mkdir(parents=True, exist_ok=False)
        return output_dir

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_dir / f"probe_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _write_records_csv(records: List[Dict[str, object]], path: Path) -> None:
    if not records:
        return

    fieldnames = list(records[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _plot_metric(records: List[Dict[str, object]], metric: str, title: str, path: Path) -> None:
    grouped = defaultdict(list)
    for record in records:
        grouped[str(record["label"])].append(float(record[metric]))

    plt.figure(figsize=(8, 5))
    for label, values in grouped.items():
        plt.hist(values, bins=min(10, max(4, len(values))), alpha=0.6, label=label)
    plt.xlabel(metric)
    plt.ylabel("count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _mean(values: List[float]) -> float:
    return sum(values) / max(len(values), 1)


def _median(values: List[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _std(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean_value = _mean(values)
    variance = sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)
    return variance ** 0.5


def _binary_auc(positive_scores: List[float], negative_scores: List[float]) -> float:
    if not positive_scores or not negative_scores:
        return 0.0

    wins = 0.0
    comparisons = len(positive_scores) * len(negative_scores)
    for pos in positive_scores:
        for neg in negative_scores:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / comparisons


def _to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _infer_pairwise_labels(grouped: Dict[str, List[Dict[str, object]]]) -> Tuple[str, str]:
    labels = list(grouped.keys())
    positive_preferences = ["incorrect", "hard", "negative", "failure", "fail"]
    negative_preferences = ["correct", "easy", "positive", "success", "pass"]

    positive_label = next((label for label in positive_preferences if label in grouped), None)
    negative_label = next((label for label in negative_preferences if label in grouped), None)

    if positive_label is None or negative_label is None:
        ordered = sorted(labels)
        negative_label = ordered[0]
        positive_label = ordered[1]

    return positive_label, negative_label


def _threshold_stats(
    positive_scores: List[float],
    negative_scores: List[float],
    threshold: float,
) -> Dict[str, object]:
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


def _summarize(
    records: List[Dict[str, object]],
    fixed_gcs_threshold: Optional[float] = None,
    fixed_low_confidence_threshold: Optional[float] = None,
    threshold_source: Optional[str] = None,
) -> Dict[str, object]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[str(record["label"])].append(record)

    summary: Dict[str, object] = {
        "overall": {"samples": len(records)},
        "labels": {},
        "pairwise": {},
    }

    split_counts: Dict[str, int] = defaultdict(int)
    for record in records:
        split_name = str(record.get("split", "")).strip().lower()
        if split_name:
            split_counts[split_name] += 1
    if split_counts:
        summary["overall"]["dataset_splits"] = dict(sorted(split_counts.items()))

    correctness_flags = [
        _to_bool(record["is_correct"])
        for record in records
        if "is_correct" in record
    ]
    if correctness_flags:
        summary["overall"]["model_accuracy"] = sum(correctness_flags) / len(correctness_flags)
        summary["overall"]["correct"] = sum(correctness_flags)
        summary["overall"]["incorrect"] = len(correctness_flags) - sum(correctness_flags)

    for label, label_records in grouped.items():
        gcs_values = [float(row["gcs"]) for row in label_records]
        confidence_values = [float(row["mean_token_probability"]) for row in label_records]
        latencies = [float(row["latency_ms"]) for row in label_records]
        label_summary: Dict[str, object] = {
            "count": len(label_records),
            "gcs_mean": _mean(gcs_values),
            "gcs_median": _median(gcs_values),
            "gcs_std": _std(gcs_values),
            "confidence_mean": _mean(confidence_values),
            "confidence_median": _median(confidence_values),
            "latency_ms_mean": _mean(latencies),
        }
        label_flags = [
            _to_bool(row["is_correct"]) for row in label_records if "is_correct" in row
        ]
        if label_flags:
            label_summary["observed_accuracy"] = sum(label_flags) / len(label_flags)
        summary["labels"][label] = label_summary

    labels = list(grouped.keys())
    if len(labels) == 2:
        positive_label, negative_label = _infer_pairwise_labels(grouped)
        positive = grouped[positive_label]
        negative = grouped[negative_label]

        positive_gcs = [float(row["gcs"]) for row in positive]
        negative_gcs = [float(row["gcs"]) for row in negative]
        positive_low_conf = [1.0 - float(row["mean_token_probability"]) for row in positive]
        negative_low_conf = [1.0 - float(row["mean_token_probability"]) for row in negative]

        gcs_threshold = 0.5 * (
            float(summary["labels"][positive_label]["gcs_median"])
            + float(summary["labels"][negative_label]["gcs_median"])
        )
        low_conf_threshold = 0.5 * (
            _median(positive_low_conf) + _median(negative_low_conf)
        )

        summary["pairwise"] = {
            "positive_label": positive_label,
            "negative_label": negative_label,
            "gcs_auc": _binary_auc(positive_gcs, negative_gcs),
            "low_confidence_auc": _binary_auc(positive_low_conf, negative_low_conf),
            "suggested_threshold": gcs_threshold,
            "suggested_low_confidence_threshold": low_conf_threshold,
            "gcs_threshold_stats": _threshold_stats(
                positive_gcs,
                negative_gcs,
                gcs_threshold,
            ),
            "low_confidence_threshold_stats": _threshold_stats(
                positive_low_conf,
                negative_low_conf,
                low_conf_threshold,
            ),
            "gcs_mean_gap": float(summary["labels"][positive_label]["gcs_mean"])
            - float(summary["labels"][negative_label]["gcs_mean"]),
            "confidence_mean_gap": float(summary["labels"][negative_label]["confidence_mean"])
            - float(summary["labels"][positive_label]["confidence_mean"]),
        }
        fixed_thresholds: Dict[str, object] = {}
        if fixed_gcs_threshold is not None:
            fixed_thresholds["gcs"] = _threshold_stats(
                positive_gcs,
                negative_gcs,
                float(fixed_gcs_threshold),
            )
        if fixed_low_confidence_threshold is not None:
            fixed_thresholds["low_confidence"] = _threshold_stats(
                positive_low_conf,
                negative_low_conf,
                float(fixed_low_confidence_threshold),
            )
        if fixed_thresholds:
            summary["pairwise"]["fixed_thresholds"] = fixed_thresholds
            if threshold_source:
                summary["pairwise"]["fixed_threshold_source"] = threshold_source

    return summary


def run_probe_experiment(
    model,
    tokenizer,
    device,
    dataset: List[Dict[str, object]],
    config: ScanConfig,
    output_base_dir: Path,
    run_name: Optional[str] = None,
    save_plots: bool = True,
    fixed_gcs_threshold: Optional[float] = None,
    fixed_low_confidence_threshold: Optional[float] = None,
    threshold_source: Optional[str] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, object], Path]:
    output_dir = _make_output_dir(output_base_dir, run_name=run_name)
    records: List[Dict[str, object]] = []

    for sample in dataset:
        scan_input = resolve_scan_prompt(sample)
        result = scan_prompt(
            model=model,
            tokenizer=tokenizer,
            prompt=scan_input,
            config=config,
            device=device,
        )
        record: Dict[str, object] = {
            "id": sample["id"],
            "label": sample["label"],
            "prompt": sample["prompt"],
            "scan_prompt": scan_input,
            "scan_text": result.generated_text,
            "gcs": result.metrics["gcs"],
            "tail_ratio": result.metrics["tail_ratio"],
            "spectral_entropy": result.metrics["spectral_entropy"],
            "top1_ratio": result.metrics["top1_ratio"],
            "mean_token_probability": result.metrics["mean_token_probability"],
            "mean_token_surprisal": result.metrics["mean_token_surprisal"],
            "latency_ms": result.latency_ms,
            "selected_layers": ",".join(str(layer) for layer in result.selected_layers),
        }
        for field in _OPTIONAL_SAMPLE_FIELDS:
            if field in sample:
                record[field] = sample[field]
        records.append(record)

    summary = _summarize(
        records,
        fixed_gcs_threshold=fixed_gcs_threshold,
        fixed_low_confidence_threshold=fixed_low_confidence_threshold,
        threshold_source=threshold_source,
    )
    _write_records_csv(records, output_dir / "probe_records.csv")
    with (output_dir / "summary.json").open("w", encoding="utf-8-sig") as handle:
        json.dump(summary, handle, indent=2)

    if save_plots:
        labels = sorted({str(record["label"]) for record in records})
        label_text = " vs ".join(labels)
        _plot_metric(
            records,
            metric="gcs",
            title=f"GCS separation on local probe prompts ({label_text})",
            path=output_dir / "gcs_histogram.png",
        )
        _plot_metric(
            records,
            metric="mean_token_probability",
            title=f"Token confidence on local probe prompts ({label_text})",
            path=output_dir / "confidence_histogram.png",
        )
    return records, summary, output_dir
