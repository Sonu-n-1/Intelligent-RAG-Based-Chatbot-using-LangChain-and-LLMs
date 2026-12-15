import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("EMBEDDING_PROVIDER", "fake")

from rag_chatbot.config import Settings  # noqa: E402


@pytest.fixture()
def settings(tmp_path) -> Settings:
    """Offline settings writing the index to a temp dir, using the bundled sample data."""
    return Settings(
        llm_provider="fake",
        embedding_provider="fake",
        persist_dir=tmp_path / "vs",
        data_dir=ROOT / "data" / "raw",
        urls_file=tmp_path / "no_urls.txt",
    ).validate()
