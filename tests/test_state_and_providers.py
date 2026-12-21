from __future__ import annotations

import json

import pytest
from conftest import TOPIC

from langgraph_research.providers import (
    DEFAULT_CORPUS,
    CallableLLMProvider,
    OfflineCorpusBackend,
    RuleBasedPlanner,
    Source,
    clean_topic,
    load_corpus,
    tokenize,
)
from langgraph_research.state import initial_state, merge_findings, summarize_findings


@pytest.mark.parametrize(
    "text,expected",
    [
        ("What is LangGraph?", ["langgraph"]),
        ("The checkpoints and the memory", ["checkpoints", "memory"]),
        ("", []),
        ("SQLite, file-based!", ["sqlite", "file", "based"]),
        ("a an the of", []),
        ("Multi-agent AI", ["multi", "agent", "ai"]),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize("topic", ["x", "LangGraph", "  spaced   topic  ", "a" * 200])
def test_clean_topic_ok(topic):
    assert clean_topic(topic) == " ".join(topic.split())


@pytest.mark.parametrize("topic", ["", "   ", "\n\t", None, "a" * 201])
def test_clean_topic_bad(topic):
    with pytest.raises(ValueError):
        clean_topic(topic)


def test_initial_state_defaults():
    s = initial_state("t", "th")
    assert s["revision"] == 0 and s["status"] == "started"
    assert s["max_questions"] == 4 and s["max_revisions"] == 2
    assert s["log"] == [] and s["feedback"] == ""


def test_initial_state_custom():
    s = initial_state("t", "th", max_questions=2, max_revisions=0)
    assert s["max_questions"] == 2 and s["max_revisions"] == 0


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (None, None, []),
        ([], [{"a": 1}], [{"a": 1}]),
        ([{"a": 1}], None, [{"a": 1}]),
        ([{"a": 1}], [{"b": 2}], [{"b": 2}]),
        ([{"a": 1}], [], []),
    ],
)
def test_merge_findings(left, right, expected):
    assert merge_findings(left, right) == expected


def test_merge_findings_copies():
    right = [{"a": 1}]
    out = merge_findings([], right)
    out.append({})
    assert len(right) == 1


def test_summarize_findings():
    f = [{"question_id": "Q1", "question": "q", "summary": "s", "sources": [{"id": "S1"}, {"id": "S2"}]}]
    assert summarize_findings(f) == [
        {"id": "Q1", "question": "q", "summary": "s", "sources": ["S1", "S2"], "status": "ok"}
    ]


def test_summarize_findings_status_and_missing_sources():
    f = [{"question_id": "Q2", "question": "q", "summary": "s", "status": "failed"}]
    assert summarize_findings(f)[0]["status"] == "failed"
    assert summarize_findings(f)[0]["sources"] == []


def test_default_corpus_unique_ids_and_https():
    ids = [s.id for s in DEFAULT_CORPUS]
    assert len(ids) == len(set(ids))
    assert all(s.url.startswith("https://") for s in DEFAULT_CORPUS)
    assert all(s.facts for s in DEFAULT_CORPUS)


def test_source_to_dict():
    d = Source("S1", "t", "p", "u", ("k",), ("f",)).to_dict()
    assert d == {"id": "S1", "title": "t", "publisher": "p", "url": "u"}


def test_load_corpus_default():
    assert load_corpus() is DEFAULT_CORPUS


def test_load_corpus_file(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps([{"id": "X1", "title": "Custom", "keywords": ["custom"], "facts": ["fact"]}]))
    c = load_corpus(p)
    assert len(c) == 1 and c[0].id == "X1" and c[0].keywords == ("custom",) and c[0].publisher == ""


@pytest.mark.parametrize("mq", [1, 2, 3])
def test_backend_limits_sources(mq):
    b = OfflineCorpusBackend(max_sources=mq)
    assert len(b.search("How does LangGraph work under the hood?", TOPIC)) <= mq


def test_backend_deterministic():
    b1, b2 = OfflineCorpusBackend(), OfflineCorpusBackend()
    q = "What is LangGraph and why does it matter?"
    assert [s.id for s in b1.search(q, TOPIC)] == [s.id for s in b2.search(q, TOPIC)]


def test_backend_counts_calls():
    b = OfflineCorpusBackend()
    b.search("q", TOPIC)
    b.search("q", TOPIC)
    assert b.calls == 2


def test_backend_relevant_sources_for_testing_question():
    ids = [s.id for s in OfflineCorpusBackend().search("How can students test and evaluate it?", TOPIC)]
    assert "S5" in ids


def test_backend_relevant_sources_for_security_question():
    ids = [s.id for s in OfflineCorpusBackend().search("What are the security risks?", "LLM agents")]
    assert "S9" in ids


def test_backend_no_match_returns_empty():
    b = OfflineCorpusBackend(corpus=(Source("Z", "zzz", "", "", ("qqqq",)),))
    assert b.search("completely unrelated", "nothing here") == []


def test_backend_custom_corpus():
    b = OfflineCorpusBackend(corpus=(Source("C1", "custom topic", "", "", ("custom",), ("f",)),))
    assert [s.id for s in b.search("custom", "custom")] == ["C1"]


def test_callable_provider_maps_fields():
    p = CallableLLMProvider(lambda q, t: [{"title": "A", "url": "https://example.org/a", "facts": ["fa"]}])
    out = p.search("q", "t")
    assert out[0].title == "A" and out[0].facts == ("fa",) and out[0].id.startswith("L")


def test_callable_provider_keeps_ids_and_defaults():
    p = CallableLLMProvider(lambda q, t: [{"id": "K1"}, {}])
    out = p.search("q", "t")
    assert out[0].id == "K1" and out[1].title == "Untitled"


def test_callable_provider_stable_ids():
    p = CallableLLMProvider(lambda q, t: [{"url": "https://example.org/x"}])
    assert p.search("q", "t")[0].id == p.search("other", "t")[0].id


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_planner_question_count(n):
    qs = RuleBasedPlanner().plan(TOPIC, "", n)
    assert len(qs) == n
    assert all(TOPIC in q for q in qs)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_planner_feedback_adds_question_and_keeps_count(n):
    qs = RuleBasedPlanner().plan(TOPIC, "add security risks", n)
    assert len(qs) == n
    assert "add security risks" in qs[-1]


def test_planner_feedback_with_single_question():
    qs = RuleBasedPlanner().plan(TOPIC, "more detail", 1)
    assert len(qs) == 2 and "more detail" in qs[-1]


def test_planner_strips_feedback_punctuation():
    qs = RuleBasedPlanner().plan(TOPIC, "  cover   costs.  ", 3)
    assert qs[-1].endswith("cover costs?")


def test_planner_normalizes_topic_whitespace():
    qs = RuleBasedPlanner().plan("  graph   agents ", "", 2)
    assert all("graph agents" in q for q in qs)


def test_planner_deterministic():
    assert RuleBasedPlanner().plan(TOPIC, "", 4) == RuleBasedPlanner().plan(TOPIC, "", 4)


def test_planner_unique_questions():
    qs = RuleBasedPlanner().plan(TOPIC, "", 6)
    assert len(set(qs)) == len(qs)
