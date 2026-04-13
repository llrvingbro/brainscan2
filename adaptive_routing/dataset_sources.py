import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .experiments import load_probe_dataset

_GSM8K_ANSWER_MARKER = "####"
_GSM8K_DEFAULT_DATASET = "openai/gsm8k"
_GSM8K_DEFAULT_CONFIG = "main"
_SPLIT_ALIASES = {
    "calibration": "calibration",
    "calib": "calibration",
    "train": "calibration",
    "validation": "test",
    "valid": "test",
    "val": "test",
    "test": "test",
    "eval": "test",
    "evaluation": "test",
}


def extract_gsm8k_final_answer(answer_text: str) -> str:
    text = str(answer_text).strip()
    if _GSM8K_ANSWER_MARKER in text:
        return text.rsplit(_GSM8K_ANSWER_MARKER, 1)[-1].strip()
    return text.strip().splitlines()[-1].strip()


def normalize_split_name(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    return _SPLIT_ALIASES.get(text, text)


def summarize_dataset_splits(dataset: List[Dict[str, object]]) -> Dict[str, int]:
    counts = Counter()
    for sample in dataset:
        split_name = normalize_split_name(sample.get("split"))
        if split_name:
            counts[split_name] += 1
    return dict(sorted(counts.items()))


def select_dataset_split(dataset: List[Dict[str, object]], split_name: str) -> List[Dict[str, object]]:
    normalized = normalize_split_name(split_name)
    if normalized in {None, "all"}:
        return list(dataset)

    filtered = [sample for sample in dataset if normalize_split_name(sample.get("split")) == normalized]
    if not filtered:
        available = ", ".join(sorted(summarize_dataset_splits(dataset).keys())) or "<none>"
        raise ValueError(
            f"Requested dataset split '{split_name}' is empty. Available splits: {available}."
        )
    return filtered


def load_probe_dataset_from_items(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
    normalized: List[Dict[str, object]] = []
    for index, item in enumerate(items):
        prompt = item.get("prompt", item.get("question"))
        if prompt is None:
            raise ValueError("Each dataset item must contain 'prompt' or 'question'.")

        expected_answer = item.get("expected_answer")
        if expected_answer is None and item.get("answer") is not None:
            expected_answer = extract_gsm8k_final_answer(str(item["answer"]))

        if item.get("label") is None and expected_answer is None:
            raise ValueError(
                "Each dataset item must contain either 'label', 'expected_answer', or 'answer'."
            )

        normalized_item: Dict[str, object] = {
            "id": item.get("id", f"sample_{index:05d}"),
            "prompt": prompt,
        }
        for key in [
            "label",
            "expected_answer",
            "answer_type",
            "tolerance",
            "task_group",
            "source_dataset",
            "source_config",
            "source_split",
            "official_solution",
        ]:
            value = item.get(key)
            if value is not None:
                normalized_item[key] = value

        if expected_answer is not None and normalized_item.get("expected_answer") is None:
            normalized_item["expected_answer"] = expected_answer
        if normalized_item.get("expected_answer") is not None and normalized_item.get("answer_type") is None:
            normalized_item["answer_type"] = "number"

        split_name = normalize_split_name(item.get("split"))
        if split_name is not None:
            normalized_item["split"] = split_name
        normalized.append(normalized_item)
    return normalized


def assign_calibration_test_split(
    dataset: List[Dict[str, object]],
    calibration_ratio: float = 0.5,
    calibration_size: Optional[int] = None,
    test_size: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, object]]:
    if not dataset:
        return []

    explicit_split_counts = summarize_dataset_splits(dataset)
    if explicit_split_counts:
        return [dict(sample, split=normalize_split_name(sample.get("split"))) for sample in dataset]

    total = len(dataset)
    if calibration_size is None and test_size is None:
        proposed = int(round(total * calibration_ratio))
        calibration_size = min(max(proposed, 1 if total > 1 else total), total - 1 if total > 1 else total)
        test_size = total - calibration_size
    elif calibration_size is None:
        test_size = min(max(int(test_size or 0), 0), total)
        calibration_size = total - test_size
    elif test_size is None:
        calibration_size = min(max(int(calibration_size), 0), total)
        test_size = total - calibration_size
    else:
        calibration_size = int(calibration_size)
        test_size = int(test_size)

    if calibration_size < 0 or test_size < 0 or calibration_size + test_size > total:
        raise ValueError(
            f"Invalid split sizes: calibration_size={calibration_size}, test_size={test_size}, total={total}."
        )
    if total > 1 and (calibration_size == 0 or test_size == 0):
        raise ValueError("Calibration/test split must leave at least one sample in each split.")

    shuffled = [dict(sample) for sample in dataset]
    random.Random(seed).shuffle(shuffled)

    prepared: List[Dict[str, object]] = []
    for index, sample in enumerate(shuffled):
        split_name = "calibration" if index < calibration_size else "test"
        prepared.append({**sample, "split": split_name})
    return prepared


def _sample_rows(
    rows: List[Dict[str, object]],
    limit: Optional[int],
    seed: int,
) -> List[Dict[str, object]]:
    if limit is None or limit >= len(rows):
        return list(rows)
    sampled = list(rows)
    random.Random(seed).shuffle(sampled)
    return sampled[:limit]


def _normalize_gsm8k_rows(
    dataset_name: str,
    config_name: str,
    calibration_rows: List[Dict[str, object]],
    test_rows: List[Dict[str, object]],
    eval_split_name: str,
) -> List[Dict[str, object]]:
    normalized: List[Dict[str, object]] = []
    for source_split, target_split, rows in [
        ("train", "calibration", calibration_rows),
        (eval_split_name, "test", test_rows),
    ]:
        for index, row in enumerate(rows):
            normalized.append(
                {
                    "id": f"gsm8k_{source_split}_{index:05d}",
                    "prompt": str(row["question"]),
                    "expected_answer": extract_gsm8k_final_answer(str(row["answer"])),
                    "answer_type": "number",
                    "task_group": "gsm8k",
                    "split": target_split,
                    "source_dataset": dataset_name,
                    "source_config": config_name,
                    "source_split": source_split,
                    "official_solution": str(row["answer"]),
                }
            )
    return normalized


def _load_gsm8k_via_datasets(
    dataset_name: str,
    config_name: str,
    cache_dir: Optional[str],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], str, List[str]]:
    from datasets import load_dataset

    dataset_dict = load_dataset(dataset_name, config_name, cache_dir=cache_dir)
    available_splits = list(dataset_dict.keys())
    if "train" not in dataset_dict:
        raise ValueError(f"Dataset '{dataset_name}' does not expose a train split. Found: {available_splits}.")

    eval_split_name = "test" if "test" in dataset_dict else "validation" if "validation" in dataset_dict else None
    if eval_split_name is None:
        raise ValueError(
            f"Dataset '{dataset_name}' must expose a validation or test split. Found: {available_splits}."
        )

    calibration_rows = [dict(row) for row in dataset_dict["train"]]
    test_rows = [dict(row) for row in dataset_dict[eval_split_name]]
    return calibration_rows, test_rows, eval_split_name, available_splits


def _download_hf_dataset_file(
    dataset_name: str,
    filename: str,
    cache_dir: Optional[str],
    local_files_only: bool,
) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=dataset_name,
        repo_type="dataset",
        filename=filename,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )


def _read_parquet_rows(path_text: str) -> List[Dict[str, object]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "GSM8K fallback loading needs 'pyarrow'. Install it with 'python -m pip install pyarrow'."
        ) from exc

    table = pq.read_table(path_text)
    return [dict(row) for row in table.to_pylist()]


def _try_download_candidates(
    dataset_name: str,
    candidates: List[str],
    cache_dir: Optional[str],
    local_files_only: bool,
) -> Tuple[str, str]:
    last_error: Optional[Exception] = None
    for candidate in candidates:
        try:
            return candidate, _download_hf_dataset_file(
                dataset_name=dataset_name,
                filename=candidate,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        except Exception as exc:  # pragma: no cover - network/cache dependent
            last_error = exc
    candidate_text = ", ".join(candidates)
    raise RuntimeError(
        f"Could not download any GSM8K parquet candidates: {candidate_text}."
    ) from last_error


def _load_gsm8k_via_parquet_fallback(
    dataset_name: str,
    config_name: str,
    cache_dir: Optional[str],
    local_files_only: bool,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], str, List[str], Dict[str, str]]:
    if dataset_name != _GSM8K_DEFAULT_DATASET or config_name != _GSM8K_DEFAULT_CONFIG:
        raise RuntimeError(
            "The parquet fallback currently supports only openai/gsm8k with config 'main'."
        )

    train_candidate, train_path = _try_download_candidates(
        dataset_name=dataset_name,
        candidates=[
            f"{config_name}/train-00000-of-00001.parquet",
            f"{config_name}/train.parquet",
        ],
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    eval_candidate, eval_path = _try_download_candidates(
        dataset_name=dataset_name,
        candidates=[
            f"{config_name}/test-00000-of-00001.parquet",
            f"{config_name}/validation-00000-of-00001.parquet",
            f"{config_name}/test.parquet",
            f"{config_name}/validation.parquet",
        ],
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )

    eval_split_name = "test" if "test" in eval_candidate else "validation"
    calibration_rows = _read_parquet_rows(train_path)
    test_rows = _read_parquet_rows(eval_path)
    file_map = {
        "train": train_candidate,
        eval_split_name: eval_candidate,
    }
    return calibration_rows, test_rows, eval_split_name, ["train", eval_split_name], file_map


def load_gsm8k_dataset(
    dataset_name: str = _GSM8K_DEFAULT_DATASET,
    config_name: str = _GSM8K_DEFAULT_CONFIG,
    cache_dir: Optional[str] = None,
    calibration_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    seed: int = 42,
    local_files_only: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    backend = "datasets"
    backend_detail: Dict[str, object] = {}
    datasets_error: Optional[Exception] = None

    try:
        calibration_rows, test_rows, eval_split_name, available_splits = _load_gsm8k_via_datasets(
            dataset_name=dataset_name,
            config_name=config_name,
            cache_dir=cache_dir,
        )
    except Exception as exc:  # pragma: no cover - environment specific
        datasets_error = exc
        calibration_rows, test_rows, eval_split_name, available_splits, file_map = _load_gsm8k_via_parquet_fallback(
            dataset_name=dataset_name,
            config_name=config_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        backend = "parquet_fallback"
        backend_detail["fallback_files"] = file_map
        backend_detail["datasets_error"] = f"{type(exc).__name__}: {exc}"

    calibration_rows = _sample_rows(calibration_rows, calibration_limit, seed=seed)
    test_rows = _sample_rows(test_rows, test_limit, seed=seed + 1)
    normalized = _normalize_gsm8k_rows(
        dataset_name=dataset_name,
        config_name=config_name,
        calibration_rows=calibration_rows,
        test_rows=test_rows,
        eval_split_name=eval_split_name,
    )

    source_info = {
        "dataset_loader": "gsm8k",
        "loader_backend": backend,
        "hf_dataset": dataset_name,
        "hf_config": config_name,
        "available_splits": available_splits,
        "mapped_splits": {
            "calibration": "train",
            "test": eval_split_name,
        },
        "split_counts": summarize_dataset_splits(normalized),
        "calibration_limit": calibration_limit,
        "test_limit": test_limit,
        "seed": seed,
        "local_files_only": bool(local_files_only),
    }
    source_info.update(backend_detail)
    if datasets_error is not None and backend == "datasets":
        source_info["datasets_error"] = f"{type(datasets_error).__name__}: {datasets_error}"
    return normalized, source_info


def load_formal_dataset(
    dataset_loader: str = "json",
    dataset_path: Optional[Path] = None,
    hf_dataset: str = _GSM8K_DEFAULT_DATASET,
    hf_config: str = _GSM8K_DEFAULT_CONFIG,
    cache_dir: Optional[str] = None,
    calibration_ratio: float = 0.5,
    calibration_size: Optional[int] = None,
    test_size: Optional[int] = None,
    calibration_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    seed: int = 42,
    local_files_only: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    normalized_loader = (dataset_loader or "json").strip().lower()
    if normalized_loader == "gsm8k":
        return load_gsm8k_dataset(
            dataset_name=hf_dataset,
            config_name=hf_config,
            cache_dir=cache_dir,
            calibration_limit=calibration_limit,
            test_limit=test_limit,
            seed=seed,
            local_files_only=local_files_only,
        )

    if dataset_path is None:
        raise ValueError("A local dataset path is required when dataset_loader is not 'gsm8k'.")

    suffix = dataset_path.suffix.lower()
    if suffix == ".jsonl":
        with dataset_path.open("r", encoding="utf-8-sig") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        normalized = load_probe_dataset_from_items(rows)
    else:
        normalized = load_probe_dataset(dataset_path)

    split_applied = assign_calibration_test_split(
        normalized,
        calibration_ratio=calibration_ratio,
        calibration_size=calibration_size,
        test_size=test_size,
        seed=seed,
    )
    source_info = {
        "dataset_loader": "json",
        "path": str(dataset_path.resolve()),
        "split_counts": summarize_dataset_splits(split_applied),
        "seed": seed,
        "calibration_ratio": calibration_ratio,
        "calibration_size": calibration_size,
        "test_size": test_size,
        "local_files_only": bool(local_files_only),
    }
    return split_applied, source_info
