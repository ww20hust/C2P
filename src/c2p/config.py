"""Configuration loading with ${...} interpolation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _resolve(node: Any, root: dict) -> Any:
    if isinstance(node, dict):
        return {k: _resolve(v, root) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(v, root) for v in node]
    if isinstance(node, str):
        def repl(match: re.Match) -> str:
            path = match.group(1).split(".")
            val: Any = root
            for part in path:
                val = val[part]
            return str(val)

        return _PATTERN.sub(repl, node)
    return node


def load_config(path: str | os.PathLike[str]) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return _resolve(raw, raw)


def save_config(cfg: dict, path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
