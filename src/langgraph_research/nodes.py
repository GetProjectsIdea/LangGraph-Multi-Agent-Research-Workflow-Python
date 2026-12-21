"""Graph nodes: planner, researcher, human_approval and writer, plus routing functions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.types import interrupt

from .providers import (
    PermanentResearchError,
    Planner,
    ResearchBackend,
    TransientResearchError,
)
from .report import render_report
from .state import ResearchState, summarize_findings

VALID_DECISIONS = ("approve", "revise", "reject")


class InvalidDecision(ValueError):
    """Raised when a resume payload is not a valid approve/revise/reject decision."""


def normalize_decision(value: Any) -> dict[str, str]:
    """Accept ``"approve"``, ``"revise: more depth"`` or ``{"decision": ..., "feedback": ...}``."""
    feedback = ""
    if isinstance(value, str):
        text = value.strip()
        decision, sep, rest = text.partition(":")
        if sep:
            feedback = rest.strip()
        decision = decision.strip().lower()
    elif isinstance(value, dict):
        decision = str(value.get("decision", "")).strip().lower()
        feedback = str(value.get("feedback") or "").strip()
    else:
        raise InvalidDecision(f"unsupported decision payload: {type(value).__name__}")
    if decision not in VALID_DECISIONS:
        raise InvalidDecision(f"decision must be one of {', '.join(VALID_DECISIONS)}, got {decision!r}")
    if decision == "revise" and not feedback:
        raise InvalidDecision("revise requires feedback explaining what to change")
    return {"decision": decision, "feedback": feedback}


def make_planner(planner: Planner) -> Callable[[ResearchState], dict[str, Any]]:
    def planner_node(state: ResearchState) -> dict[str, Any]:
        revision = state.get("revision", 0)
        feedback = state.get("feedback", "") if revision > 0 else ""
        questions = planner.plan(state["topic"], feedback, state.get("max_questions", 4))
        sub_questions = [{"id": f"Q{i}", "question": q} for i, q in enumerate(questions, start=1)]
        return {
            "sub_questions": sub_questions,
            "status": "planned",
            "log": [f"planner: revision {revision}, {len(sub_questions)} sub-questions"],
        }

    return planner_node


def rank_facts(sources: list[Any], question: str) -> list[str]:
    """Collect facts from sources, putting facts closest to the sub-question first."""
    from .providers import tokenize

    q = set(tokenize(question))
    facts: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for rank, s in enumerate(sources):
        for fact in s.facts:
            if fact in seen:
                continue
            seen.add(fact)
            facts.append((-len(q & set(tokenize(fact))), rank, fact))
    facts.sort(key=lambda x: (x[0], x[1]))
    return [f for _, _, f in facts]


def research_one(
    backend: ResearchBackend, question: str, topic: str, max_attempts: int
) -> tuple[list[Any], int, str | None]:
    """Search one sub-question with bounded retries. Returns (sources, attempts, error)."""
    attempts = 0
    last_error: str | None = None
    while attempts < max_attempts:
        attempts += 1
        try:
            return backend.search(question, topic), attempts, None
        except TransientResearchError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        except PermanentResearchError as exc:
            return [], attempts, f"{type(exc).__name__}: {exc}"
    return [], attempts, last_error


def make_researcher(backend: ResearchBackend, max_attempts: int = 3) -> Callable[[ResearchState], dict[str, Any]]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    def researcher_node(state: ResearchState) -> dict[str, Any]:
        topic = state["topic"]
        findings: list[dict[str, Any]] = []
        errors: list[str] = []
        for sq in state.get("sub_questions", []):
            sources, attempts, error = research_one(backend, sq["question"], topic, max_attempts)
            if error:
                errors.append(f"{sq['id']}: {error} (after {attempts} attempt{'s' if attempts != 1 else ''})")
            facts = rank_facts(sources, sq["question"])
            if sources:
                summary = " ".join(facts[:3])
                status = "ok"
            else:
                summary = "No sources were found for this sub-question." if not error else "Research failed: " + error
                status = "failed" if error else "empty"
            findings.append(
                {
                    "question_id": sq["id"],
                    "question": sq["question"],
                    "summary": summary,
                    "facts": facts,
                    "sources": [s.to_dict() for s in sources],
                    "attempts": attempts,
                    "status": status,
                }
            )
        return {
            "findings": findings,
            "research_errors": errors,
            "status": "researched",
            "log": [f"researcher: {len(findings)} findings, {len(errors)} errors"],
        }

    return researcher_node


def human_approval_node(state: ResearchState) -> dict[str, Any]:
    """Pause for a human decision using LangGraph ``interrupt()``."""
    revision = state.get("revision", 0)
    max_revisions = state.get("max_revisions", 2)
    payload = {
        "type": "human_approval",
        "topic": state["topic"],
        "revision": revision,
        "revisions_left": max(0, max_revisions - revision),
        "findings": summarize_findings(state.get("findings", [])),
        "research_errors": state.get("research_errors", []),
        "options": list(VALID_DECISIONS),
    }
    raw = interrupt(payload)
    decision = normalize_decision(raw)
    update: dict[str, Any] = {
        "decisions": [{"revision": revision, **decision}],
        "log": [f"human_approval: revision {revision}, decision {decision['decision']}"],
    }
    if decision["decision"] == "approve":
        update["status"] = "approved"
    elif decision["decision"] == "reject":
        update["status"] = "rejected"
    else:
        if revision >= max_revisions:
            update["status"] = "rejected"
            update["decisions"] = [{"revision": revision, "decision": "revise", "feedback": decision["feedback"],
                                    "note": "revision limit reached"}]
        else:
            update["status"] = "revision_requested"
            update["feedback"] = decision["feedback"]
            update["feedback_history"] = [decision["feedback"]]
            update["revision"] = revision + 1
    return update


def writer_node(state: ResearchState) -> dict[str, Any]:
    return {
        "report_markdown": render_report(dict(state)),
        "status": "completed",
        "log": ["writer: report generated"],
    }


def route_after_approval(state: ResearchState) -> str:
    status = state.get("status")
    if status == "approved":
        return "writer"
    if status == "revision_requested":
        return "planner"
    return "__end__"


def route_after_research(state: ResearchState) -> str:
    """Skip human review only if every sub-question failed; otherwise ask the human."""
    findings = state.get("findings", [])
    if findings and all(f.get("status") == "failed" for f in findings):
        return "__end__"
    return "human_approval"
