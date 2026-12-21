"""LangGraph multi-agent research workflow with SQLite checkpoints and human approval."""

from .graph import ResearchWorkflow, WorkflowError, build_graph, open_checkpointer
from .providers import OfflineCorpusBackend, RuleBasedPlanner

__version__ = "1.0.0"
__all__ = [
    "OfflineCorpusBackend",
    "ResearchWorkflow",
    "RuleBasedPlanner",
    "WorkflowError",
    "build_graph",
    "open_checkpointer",
]
