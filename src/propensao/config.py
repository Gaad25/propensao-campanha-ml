"""Leitura do config.yaml."""
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]


def carregar_config(caminho: Path | None = None) -> dict:
    with open(caminho or RAIZ / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
