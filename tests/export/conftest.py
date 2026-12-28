"""Shared fixtures for the export tests. No network access (AGENTS.md 7.2)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "tiny-llama"

if str(REPO_ROOT / "export") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "export"))


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def tiny_config():
    from llama_iree_export.models.base import TinyConfig

    cfg = TinyConfig.from_json(FIXTURES / "config.json")
    return cfg


@pytest.fixture
def tiny_weights(tiny_config):
    from llama_iree_export.models.base import tiny_weights as make

    return make(tiny_config)