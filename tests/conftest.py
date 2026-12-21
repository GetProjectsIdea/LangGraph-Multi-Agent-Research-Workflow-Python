from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langgraph_research.graph import ResearchWorkflow, build_graph, open_checkpointer
from langgraph_research.providers import OfflineCorpusBackend

TOPIC = "LangGraph multi-agent research workflow"


@pytest.fixture
def db(tmp_path):
    return tmp_path / "checkpoints.sqlite"


@pytest.fixture
def backend():
    return OfflineCorpusBackend()


@pytest.fixture
def workflow(db, backend):
    with open_checkpointer(db) as saver:
        yield ResearchWorkflow(build_graph(backend=backend, checkpointer=saver))
