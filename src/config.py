"""Layered configuration loading.

A run config is assembled as

    base.yaml  <-  datasets/<dataset>.yaml  <-  models/<model>.yaml  <-  overrides

with later layers deep-merging over earlier ones. Keeping the layers separate is
what makes the ablation grid tractable: an ablation is just a list of dotted-key
overrides applied on top of the same base configuration as the main run.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml

CONFIG_ROOT = Path(__file__).resolve().parent.parent / "configs"


class Config(dict):
    """A dict that also supports dotted-key get/set and attribute reads."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - attribute protocol
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node: dict = self
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _coerce(text: str) -> Any:
    """Parse a command-line override value using YAML scalar rules."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def load_config(
    dataset: str,
    model: str,
    pred_len: int | None = None,
    seed: int | None = None,
    overrides: Mapping[str, Any] | None = None,
    cli_sets: list[str] | None = None,
) -> Config:
    """Build the full config for one run.

    ``overrides`` takes dotted keys mapped to values (used by the ablation
    driver); ``cli_sets`` takes raw ``key=value`` strings from argparse.
    """
    cfg = _read_yaml(CONFIG_ROOT / "base.yaml")
    cfg = deep_merge(cfg, _read_yaml(CONFIG_ROOT / "datasets" / f"{dataset.lower()}.yaml"))
    cfg = deep_merge(cfg, _read_yaml(CONFIG_ROOT / "models" / f"{model.lower()}.yaml"))
    cfg = Config(cfg)

    if pred_len is not None:
        cfg.set_path("data.pred_len", int(pred_len))
    if seed is not None:
        cfg.set_path("train.seed", int(seed))
    for dotted, value in (overrides or {}).items():
        cfg.set_path(dotted, value)
    for item in cli_sets or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        cfg.set_path(dotted.strip(), _coerce(raw.strip()))

    return cfg


def run_name(cfg: Config, tag: str = "") -> str:
    """Stable identifier used for the result filename and for resume checks."""
    parts = [
        str(cfg.get_path("data.name")),
        str(cfg.get_path("model.name")),
        f"L{cfg.get_path('data.seq_len')}",
        f"H{cfg.get_path('data.pred_len')}",
        f"s{cfg.get_path('train.seed')}",
    ]
    if tag:
        parts.append(tag)
    return "_".join(parts)
