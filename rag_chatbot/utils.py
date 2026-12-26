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
    for noisy in ("httpx", "httpx2", "httpcore", "chromadb", "urllib3", "sentence_transformers", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Harmless "unauthenticated requests to the HF Hub" notice (an HF token is optional).
    for name in ("huggingface_hub", "huggingface_hub.utils._http"):
        logging.getLogger(name).setLevel(logging.ERROR)


def skip_streamlit_email_prompt() -> None:
    """Streamlit asks for an e-mail on its very first start and waits for an answer, which looks like
    a hang. An (empty) credentials file in the user's home folder is Streamlit's own way to skip it."""
    from pathlib import Path

    cred = Path.home() / ".streamlit" / "credentials.toml"
    try:
        if not cred.exists():
            cred.parent.mkdir(parents=True, exist_ok=True)
            cred.write_text('[general]\nemail = ""\n', encoding="utf-8")
    except OSError:  # read-only home etc.: harmless, the user can just press Enter at the prompt
        pass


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
