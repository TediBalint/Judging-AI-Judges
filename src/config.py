"""YAML config loading with inheritance (`base:`) and command-line overrides (`--set a.b=1`)."""

import copy
from pathlib import Path

import yaml

from src.paths import resolve


def deep_merge(base, override):
    """Recursively merge `override` into a copy of `base` (dicts merge, everything else replaces)."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path):
    """Load a YAML config. A `base:` key (path relative to project root) is loaded first and overridden."""
    path = resolve(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = deep_merge(load_config(base), cfg)
    return cfg


def set_by_dotted_key(cfg, dotted_key, value):
    node = cfg
    *parents, last = dotted_key.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[last] = value


def apply_overrides(cfg, overrides):
    """Apply `key.sub=value` strings. Values are parsed as YAML, so `3`, `true`, `null`, `[a, b]` work."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got: {item!r}")
        key, raw_value = item.split("=", 1)
        set_by_dotted_key(cfg, key.strip(), yaml.safe_load(raw_value))
    return cfg


def save_config(cfg, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
