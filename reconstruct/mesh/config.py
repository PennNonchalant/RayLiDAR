"""Mesh reconstruction configuration loading and canonical hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_source"] = str(path.resolve())
    return cfg


def canonical_json(cfg: dict) -> str:
    payload = {
        key: value for key, value in cfg.items() if not key.startswith("_")
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()


__all__ = ["canonical_json", "config_sha256", "load_config"]
