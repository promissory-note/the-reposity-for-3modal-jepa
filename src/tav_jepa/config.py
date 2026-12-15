from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_PATH = PROJECT_ROOT / "configs/data.yaml"


def resolve_path(path):
    return PROJECT_ROOT / path


def _overlay(dst, src):
    for key, value in src.items():
        if isinstance(value, dict):
            _overlay(dst.setdefault(key, {}), value)
        else:
            dst[key] = value


def load_config(*overrides):
    config = {}
    for path in ("configs/base.yaml", DATA_CONFIG_PATH, *overrides):
        if path is not None:
            _overlay(config, yaml.safe_load(resolve_path(path).read_text()))
    return config


def load_data_config():
    return load_config()
