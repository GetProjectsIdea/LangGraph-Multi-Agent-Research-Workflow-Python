"""Build and drive the multi-agent research graph with a persistent SQLite checkpointer."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .nodes import (
    human_approval_node,
    make_planner,
    make_researcher,
    normalize_decision,
    route_after_approval,
    route_after_research,
    writer_node,
)
from .providers import (
    OfflineCorpusBackend,
    Planner,
    ResearchBackend,
    RuleBasedPlanner,
    clean_topic,
)
from .state import TERMINAL_STATUSES, ResearchState, initial_state


class WorkflowError(RuntimeError):
    """User-facing error, e.g. unknown thread or a thread that is not waiting for approval."""


def build_graph(
    backend: ResearchBackend | None = None,
    planner: Planner | None = None,
    checkpointer: Any = None,
    max_attempts: int = 3,
):
    """Compile the research graph.

    START -> planner -> researcher -> human_approval --approve--> writer -> END
                                          ^                 |
                                          +-----revise------+
                                                            +--reject--> END
    """
    backend = backend or OfflineCorpusBackend()
    planner = planner or RuleBasedPlanner()
    g = StateGraph(ResearchState)
    g.add_node("planner", make_planner(planner))
    g.add_node("researcher", make_researcher(backend, max_attempts=max_attempts))
    g.add_node("human_approval", human_approval_node)
    g.add_node("writer", writer_node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_conditional_edges(
        "researcher", route_after_research, {"human_approval": "human_approval", "__end__": END}
    )
    g.add_conditional_edges(
        "human_approval", route_after_approval, {"writer": "writer", "planner": "planner", "__end__": END}
    )
    g.add_edge("writer", END)
    return g.compile(checkpointer=checkpointer)


@contextmanager
def open_checkpointer(db_path: str | Path) -> Iterator[SqliteSaver]:
    """Open a SQLite checkpointer; the file survives process restarts."""
    path = Path(db_path)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


def thread_config(thread_id: str) -> dict[str, Any]:
    if not thread_id or not thread_id.strip():
        raise WorkflowError("thread_id must not be empty")
    return {"configurable": {"thread_id": thread_id.strip()}}


def pending_interrupt(snapshot: Any) -> dict[str, Any] | None:
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value
    return None


class ResearchWorkflow:
    """High-level API used by the CLI and tests."""

    def __init__(self, graph: Any):
        self.graph = graph

    def _snapshot(self, thread_id: str):
        snap = self.graph.get_state(thread_config(thread_id))
        if not snap.values:
            raise WorkflowError(f"unknown thread: {thread_id}")
        return snap

    def start(self, topic: str, thread_id: str, max_questions: int = 4, max_revisions: int = 2) -> dict[str, Any]:
        topic = clean_topic(topic)
        cfg = thread_config(thread_id)
        if self.graph.get_state(cfg).values:
            raise WorkflowError(f"thread already exists: {thread_id}")
        if not 1 <= max_questions <= 6:
            raise WorkflowError("max_questions must be between 1 and 6")
        if max_revisions < 0:
            raise WorkflowError("max_revisions must be 0 or more")
        self.graph.invoke(initial_state(topic, thread_id.strip(), max_questions, max_revisions), cfg)
        return self.status(thread_id)

    def resume(self, thread_id: str, decision: Any, feedback: str | None = None) -> dict[str, Any]:
        snap = self._snapshot(thread_id)
        if pending_interrupt(snap) is None:
            raise WorkflowError(
                f"thread {thread_id} is not waiting for approval (status: {snap.values.get('status')})"
            )
        if isinstance(decision, str) and feedback:
            payload: Any = {"decision": decision, "feedback": feedback}
        else:
            payload = decision
        normalize_decision(payload)  # validate before touching the checkpoint
        self.graph.invoke(Command(resume=payload), thread_config(thread_id))
        return self.status(thread_id)

    def status(self, thread_id: str) -> dict[str, Any]:
        snap = self._snapshot(thread_id)
        values = dict(snap.values)
        intr = pending_interrupt(snap)
        status = values.get("status")
        if intr is not None:
            phase = "awaiting_approval"
        elif status in TERMINAL_STATUSES:
            phase = status
        elif status == "researched" and not snap.next:
            phase = "failed"
        elif snap.next:
            phase = "in_progress"
        else:
            phase = status or "unknown"
        return {
            "thread_id": thread_id,
            "topic": values.get("topic"),
            "phase": phase,
            "status": status,
            "revision": values.get("revision", 0),
            "next": list(snap.next),
            "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
            "sub_questions": values.get("sub_questions", []),
            "findings": values.get("findings", []),
            "research_errors": values.get("research_errors", []),
            "decisions": values.get("decisions", []),
            "feedback_history": values.get("feedback_history", []),
            "pending_review": intr,
            "report_markdown": values.get("report_markdown", ""),
            "log": values.get("log", []),
            "values": values,
        }

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        self._snapshot(thread_id)
        rows = []
        for snap in self.graph.get_state_history(thread_config(thread_id)):
            meta = snap.metadata or {}
            rows.append(
                {
                    "step": meta.get("step"),
                    "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
                    "next": list(snap.next),
                    "status": snap.values.get("status"),
                    "source": meta.get("source"),
                    "interrupted": pending_interrupt(snap) is not None,
                }
            )
        rows.reverse()
        return rows

    def list_threads(self) -> list[str]:
        saver = self.graph.checkpointer
        ids = {c.config["configurable"]["thread_id"] for c in saver.list(None)}
        return sorted(ids)
