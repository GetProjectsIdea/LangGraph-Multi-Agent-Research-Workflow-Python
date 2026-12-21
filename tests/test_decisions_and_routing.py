from __future__ import annotations

import pytest
from conftest import TOPIC

from langgraph_research.nodes import (
    InvalidDecision,
    make_researcher,
    normalize_decision,
    rank_facts,
    research_one,
    route_after_approval,
    route_after_research,
)
from langgraph_research.providers import (
    OfflineCorpusBackend,
    PermanentResearchError,
    Source,
    TransientResearchError,
)


@pytest.mark.parametrize(
    "value,decision,feedback",
    [
        ("approve", "approve", ""),
        ("APPROVE", "approve", ""),
        ("  reject ", "reject", ""),
        ("Reject", "reject", ""),
        ({"decision": "approve"}, "approve", ""),
        ({"decision": "REJECT"}, "reject", ""),
        ({"decision": "revise", "feedback": "more depth"}, "revise", "more depth"),
        ("revise: more depth", "revise", "more depth"),
        ("revise:more:depth", "revise", "more:depth"),
        ({"decision": "approve", "feedback": None}, "approve", ""),
        ({"decision": " revise ", "feedback": " x "}, "revise", "x"),
    ],
)
def test_normalize_valid(value, decision, feedback):
    assert normalize_decision(value) == {"decision": decision, "feedback": feedback}


@pytest.mark.parametrize(
    "value",
    [
        "revise",
        "revise:",
        {"decision": "revise"},
        {"decision": "revise", "feedback": "   "},
        "maybe",
        "",
        {"decision": ""},
        {},
        None,
        42,
        ["approve"],
        "approve now",
    ],
)
def test_normalize_invalid(value):
    with pytest.raises(InvalidDecision):
        normalize_decision(value)


def test_invalid_decision_is_value_error():
    assert issubclass(InvalidDecision, ValueError)


@pytest.mark.parametrize(
    "status,expected",
    [
        ("approved", "writer"),
        ("revision_requested", "planner"),
        ("rejected", "__end__"),
        ("researched", "__end__"),
        (None, "__end__"),
    ],
)
def test_route_after_approval(status, expected):
    assert route_after_approval({"status": status} if status else {}) == expected


@pytest.mark.parametrize(
    "statuses,expected",
    [
        (["ok", "ok"], "human_approval"),
        (["ok", "failed"], "human_approval"),
        (["failed", "empty"], "human_approval"),
        (["empty", "empty"], "human_approval"),
        (["failed", "failed"], "__end__"),
        (["failed"], "__end__"),
        ([], "human_approval"),
    ],
)
def test_route_after_research(statuses, expected):
    assert route_after_research({"findings": [{"status": s} for s in statuses]}) == expected


def test_route_after_research_missing_findings():
    assert route_after_research({}) == "human_approval"


class Flaky:
    def __init__(self, fail_times, exc=TransientResearchError):
        self.fail_times = fail_times
        self.exc = exc
        self.calls = 0

    def search(self, q, t):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc("boom")
        return [Source("A", "a", "", "", (), ("fact",))]


@pytest.mark.parametrize(
    "fail_times,max_attempts,ok,attempts",
    [
        (0, 3, True, 1),
        (1, 3, True, 2),
        (2, 3, True, 3),
        (3, 3, False, 3),
        (5, 3, False, 3),
        (1, 1, False, 1),
        (0, 1, True, 1),
        (4, 5, True, 5),
    ],
)
def test_research_one_bounded_retries(fail_times, max_attempts, ok, attempts):
    b = Flaky(fail_times)
    sources, used, error = research_one(b, "q", "t", max_attempts)
    assert (error is None) is ok
    assert used == attempts
    assert b.calls == attempts
    assert bool(sources) is ok


def test_research_one_permanent_error_no_retry():
    b = Flaky(10, PermanentResearchError)
    sources, used, error = research_one(b, "q", "t", 5)
    assert sources == [] and used == 1 and "PermanentResearchError" in error


def test_research_one_error_message_contains_reason():
    _, _, error = research_one(Flaky(10), "q", "t", 2)
    assert "TransientResearchError: boom" in error


def test_make_researcher_rejects_zero_attempts():
    with pytest.raises(ValueError):
        make_researcher(OfflineCorpusBackend(), max_attempts=0)


def test_rank_facts_prefers_question_overlap():
    srcs = [
        Source("A", "", "", "", (), ("Totally generic statement.",)),
        Source("B", "", "", "", (), ("Checkpoints persist graph state.",)),
    ]
    assert rank_facts(srcs, "How do checkpoints work?")[0] == "Checkpoints persist graph state."


def test_rank_facts_dedups_and_empty():
    s = Source("A", "", "", "", (), ("same", "same"))
    assert rank_facts([s, s], "q") == ["same"]
    assert rank_facts([], "q") == []


def _state(questions):
    return {"topic": TOPIC, "sub_questions": [{"id": f"Q{i}", "question": q} for i, q in enumerate(questions, 1)]}


def test_researcher_node_success():
    out = make_researcher(OfflineCorpusBackend())(_state(["What is LangGraph?", "How do checkpoints work?"]))
    assert [f["question_id"] for f in out["findings"]] == ["Q1", "Q2"]
    assert all(f["status"] == "ok" for f in out["findings"])
    assert out["research_errors"] == []
    assert out["status"] == "researched"


def test_researcher_node_transient_recovers():
    q = "What is LangGraph?"
    b = OfflineCorpusBackend(fail_times=2, fail_questions={q})
    out = make_researcher(b, max_attempts=3)(_state([q]))
    assert out["findings"][0]["status"] == "ok"
    assert out["findings"][0]["attempts"] == 3


def test_researcher_node_transient_exhausted():
    q = "What is LangGraph?"
    b = OfflineCorpusBackend(fail_times=5, fail_questions={q})
    out = make_researcher(b, max_attempts=3)(_state([q]))
    f = out["findings"][0]
    assert f["status"] == "failed" and f["attempts"] == 3
    assert "after 3 attempts" in out["research_errors"][0]
    assert f["summary"].startswith("Research failed")


def test_researcher_node_permanent_failure_single_attempt():
    q = "What is LangGraph?"
    b = OfflineCorpusBackend(permanent_fail_questions={q})
    out = make_researcher(b)(_state([q, "How do checkpoints work?"]))
    assert out["findings"][0]["attempts"] == 1
    assert out["findings"][1]["status"] == "ok"
    assert len(out["research_errors"]) == 1


def test_researcher_node_empty_results():
    b = OfflineCorpusBackend(corpus=(Source("Z", "zzz", "", "", ("qqqq",)),))
    out = make_researcher(b)(_state(["nothing matches here"]))
    assert out["findings"][0]["status"] == "empty"
    assert out["findings"][0]["summary"] == "No sources were found for this sub-question."


def test_researcher_node_no_questions():
    out = make_researcher(OfflineCorpusBackend())({"topic": TOPIC})
    assert out["findings"] == [] and out["research_errors"] == []
