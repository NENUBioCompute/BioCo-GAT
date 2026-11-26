from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ConfigError(f"Configuration must be a mapping: {path}")
    cfg = deepcopy(cfg)
    cfg["_config_path"] = str(path)
    # A deployment can relocate the checkout without editing the committed
    # Linux config (useful for validation on Windows or another cluster).
    configured_root = os.environ.get("PRIORHG_PROJECT_ROOT") or cfg.get("project_root")
    if configured_root:
        root = Path(str(configured_root)).expanduser()
        if not root.is_absolute():
            root = path.parent.parent / root
        cfg["_project_root"] = str(root.resolve())
    else:
        # Demo and portable configs remain relative to this checkout.
        cfg["_project_root"] = str(path.parent.parent.resolve())
    _resolve_paths(cfg)
    _validate(cfg)
    return cfg


def _resolve_paths(cfg: dict[str, Any]) -> None:
    project_root = Path(cfg["_project_root"])
    data_root = Path(cfg["data"]["root"])
    if not data_root.is_absolute():
        data_root = (project_root / data_root).resolve()
    cfg["data"]["root"] = str(data_root)
    for key, value in list(cfg.get("paths", {}).items()):
        p = Path(value)
        if not p.is_absolute():
            p = (project_root / p).resolve()
        cfg["paths"][key] = str(p)


def data_path(cfg: dict[str, Any], key: str, *, optional: bool = False) -> Path | None:
    value = cfg["data"].get(key)
    if value in (None, ""):
        if optional:
            return None
        raise ConfigError(f"Missing data.{key}")
    path = Path(value)
    if not path.is_absolute():
        path = Path(cfg["data"]["root"]) / path
    if optional and not path.exists():
        return None
    return path.resolve()


def ensure_output_dirs(cfg: dict[str, Any]) -> None:
    for key in ("artifact_dir", "output_dir"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    for key, value in cfg["paths"].items():
        if key not in {"artifact_dir", "output_dir"}:
            Path(value).parent.mkdir(parents=True, exist_ok=True)


def _validate(cfg: dict[str, Any]) -> None:
    required = ["data", "paths", "split", "model", "training", "loss", "gates"]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ConfigError(f"Missing configuration sections: {missing}")
    relations = cfg["data"].get("relations", [])
    if not relations or len(set(relations)) != len(relations):
        raise ConfigError("data.relations must be a non-empty unique list")
    ratios = [
        float(cfg["split"][f"{name}_ratio"])
        for name in ("message", "train", "val", "test")
    ]
    if any(value < 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-8:
        raise ConfigError(
            "split message/train/val/test ratios must be non-negative and sum to 1"
        )
    if cfg["model"]["conv_type"] not in {"sage", "gatv2"}:
        raise ConfigError("model.conv_type must be 'sage' or 'gatv2'")
    hidden = int(cfg["model"]["hidden_dim"])
    heads = int(cfg["model"].get("heads", 1))
    if hidden % heads:
        raise ConfigError("model.hidden_dim must be divisible by model.heads")
    adapter = cfg.get("adapter", {})
    if adapter.get("enabled", False):
        required_adapter = ["source_hypergraph_dir", "knowledgebase_dir"]
        missing_adapter = [key for key in required_adapter if not adapter.get(key)]
        if missing_adapter:
            raise ConfigError(f"Missing adapter settings: {missing_adapter}")
        policy = str(adapter.get("feature_policy", "external_only"))
        if policy != "external_only":
            raise ConfigError(
                "Only adapter.feature_policy='external_only' is supported for the real-data workflow"
            )
