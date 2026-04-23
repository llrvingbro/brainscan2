import os
from pathlib import Path
from typing import Optional, Tuple

_DATA_ROOT_ENV = "ADAPTIVE_ROUTING_DATA_ROOT"


def resolve_data_root(data_root: Optional[str] = None) -> Optional[Path]:
    value = data_root or os.environ.get(_DATA_ROOT_ENV)
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return Path(text).expanduser()


def resolve_cache_dir(
    cache_dir: Optional[str] = None,
    data_root: Optional[str] = None,
) -> Optional[str]:
    if cache_dir is not None and str(cache_dir).strip():
        return str(Path(cache_dir).expanduser())

    root = resolve_data_root(data_root)
    if root is None:
        return None
    return str(root / "hf-cache")


def resolve_output_dir(
    output_dir: Optional[str],
    default_output_dir: str,
    data_root: Optional[str] = None,
    relative_subdir: Optional[str] = None,
) -> str:
    if output_dir is not None and str(output_dir).strip():
        return str(Path(output_dir).expanduser())

    root = resolve_data_root(data_root)
    if root is None:
        return default_output_dir
    if relative_subdir is None:
        return str(root / "outputs")
    return str(root / "outputs" / relative_subdir)


def prepare_runtime_dirs(
    cache_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    data_root: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    resolved_cache_dir = resolve_cache_dir(cache_dir=cache_dir, data_root=data_root)
    resolved_output_dir = str(Path(output_dir).expanduser()) if output_dir else None

    for path_text in [resolved_cache_dir, resolved_output_dir]:
        if path_text is None:
            continue
        Path(path_text).mkdir(parents=True, exist_ok=True)

    return resolved_cache_dir, resolved_output_dir

