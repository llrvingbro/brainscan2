import argparse
import json
from pathlib import Path
from typing import Any, Dict


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config file. CLI flags override config values.",
    )


def _load_config_payload(path_text: str) -> Dict[str, Any]:
    path = Path(path_text)
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError("Config file must contain a top-level JSON object.")
    return payload


def parse_args_with_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, _ = config_parser.parse_known_args()

    if config_args.config:
        parser.set_defaults(**_load_config_payload(config_args.config))

    args = parser.parse_args()
    return args
