import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def timestamp_string() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_run_dir(base_dir: Path, prefix: str, run_name: Optional[str] = None) -> Path:
    directory_name = run_name if run_name else f"{prefix}_{timestamp_string()}"
    output_dir = base_dir / directory_name
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8-sig") as handle:
        json.dump(payload, handle, indent=2)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _collect_dataset_splits(dataset: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for sample in dataset:
        split_name = str(sample.get("split", "")).strip().lower()
        if not split_name:
            continue
        grouped.setdefault(split_name, []).append(sample)
    return grouped


def save_prepared_dataset_bundle(
    output_dir: Path,
    dataset: List[Dict[str, object]],
    label_summary: Dict[str, object],
    metadata: Optional[Dict[str, object]] = None,
) -> Path:
    bundle = {
        "metadata": metadata or {},
        "label_summary": label_summary,
        "dataset": dataset,
    }
    bundle_path = output_dir / "prepared_dataset_bundle.json"
    write_json(bundle_path, bundle)
    write_json(output_dir / "prepared_dataset.json", dataset)
    write_json(output_dir / "label_summary.json", label_summary)

    split_groups = _collect_dataset_splits(dataset)
    if split_groups:
        write_json(
            output_dir / "dataset_split_summary.json",
            {name: len(rows) for name, rows in sorted(split_groups.items())},
        )
        for split_name, rows in split_groups.items():
            write_json(output_dir / f"prepared_dataset_{split_name}.json", rows)

    if metadata is not None:
        write_json(output_dir / "prepare_manifest.json", metadata)
    return bundle_path


def load_prepared_dataset_bundle(
    path: Path,
) -> Tuple[List[Dict[str, object]], Dict[str, object], Dict[str, object]]:
    payload = read_json(path)
    if isinstance(payload, list):
        return payload, {}, {"bundle_format": "list_only", "source_path": str(path.resolve())}

    if not isinstance(payload, dict) or "dataset" not in payload:
        raise ValueError(
            "Prepared dataset bundle must be either a JSON list or an object with a 'dataset' field."
        )

    dataset = payload["dataset"]
    label_summary = payload.get("label_summary", {})
    metadata = payload.get("metadata", {})
    if not isinstance(dataset, list):
        raise ValueError("Prepared dataset bundle 'dataset' field must be a JSON list.")
    return dataset, label_summary, metadata
