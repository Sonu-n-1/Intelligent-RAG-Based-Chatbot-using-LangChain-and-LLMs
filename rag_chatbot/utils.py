"""Small shared helpers (lazy imports, env checks, logging)."""
from __future__ import annotations

import importlib
import logging
import os
from typing import Any


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence very chatty third-party loggers.
    for noisy in ("httpx", "httpcore", "chromadb", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def import_attr(module: str, attr: str, pip_name: str) -> Any:
    """Import `module.attr` lazily with a helpful error if the package is missing."""
    try:
        return getattr(importlib.import_module(module), attr)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            f"The package '{pip_name}' is required for this configuration. "
            f"Install it with:  pip install {pip_name}"
        ) from exc


def require_env(name: str, hint: str = "") -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set. {hint}".strip())
    return value
