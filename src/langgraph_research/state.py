"""Shared graph state and small state helpers."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_findings(left: list[dict[str, Any]] | None, right: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Reducer for ``findings``.

    The researcher returns the complete, ordered list of findings for the current
    revision, so the newest value replaces the old one. Returning ``None`` keeps
    the previous value.
    """
    if right is None:
        return list(left or [])
    return list(right)


class ResearchState(TypedDict, total=False):
    """State that flows through the research graph and is saved in every checkpoint."""

    topic: str
    thread_id: str
    max_questions: int
    max_revisions: int
    sub_questions: list[dict[str, Any]]
    findings: Annotated[list[dict[str, Any]], merge_findings]
    research_errors: list[str]
    feedback: str
    feedback_history: Annotated[list[str], operator.add]
    decisions: Annotated[list[dict[str, Any]], operator.add]
    revision: int
    status: str
    report_markdown: str
    log: Annotated[list[str], operator.add]


TERMINAL_STATUSES = ("completed", "rejected")


def initial_state(topic: str, thread_id: str, max_questions: int = 4, max_revisions: int = 2) -> ResearchState:
    """Build the input state for a new research run."""
    return {
        "topic": topic,
        "thread_id": thread_id,
        "max_questions": max_questions,
        "max_revisions": max_revisions,
        "revision": 0,
        "status": "started",
        "feedback": "",
        "log": [],
    }


def summarize_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact view of findings shown to the human reviewer."""
    return [
        {
            "id": f["question_id"],
            "question": f["question"],
            "summary": f["summary"],
            "sources": [s["id"] for s in f.get("sources", [])],
            "status": f.get("status", "ok"),
        }
        for f in findings
    ]
