"""Research backends and planners.

Two kinds of components are pluggable:

* ``ResearchBackend`` gathers evidence for one sub-question.
* ``Planner`` / ``Writer`` can be swapped for LLM-backed versions.

``OfflineCorpusBackend`` and the rule-based planner/writer are deterministic and
need no API key, so tests and demos run fully offline. ``CallableLLMProvider``
shows how to wrap any live chat model or search API behind the same interface.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class TransientResearchError(RuntimeError):
    """Temporary failure (timeout, rate limit). Safe to retry."""


class PermanentResearchError(RuntimeError):
    """Failure that retrying will not fix (bad configuration, unknown source)."""


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    publisher: str
    url: str
    keywords: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "title": self.title, "publisher": self.publisher, "url": self.url}


class ResearchBackend(Protocol):
    def search(self, question: str, topic: str) -> list[Source]: ...


class Planner(Protocol):
    def plan(self, topic: str, feedback: str, max_questions: int) -> list[str]: ...


_STOP = {
    "a", "an", "the", "of", "for", "in", "on", "to", "and", "or", "is", "are", "what", "how", "why",
    "which", "does", "do", "with", "by", "about", "can", "be", "it", "its", "that", "this", "from",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


# A small, bundled corpus of documentation pages so the demo is reproducible offline.
# Keywords are grouped by research angle: definition, internals, trade-offs, testing and pitfalls.
DEFAULT_CORPUS: tuple[Source, ...] = (
    Source(
        "S1", "LangGraph overview", "LangChain Docs", "https://docs.langchain.com/oss/python/langgraph/overview",
        ("langgraph", "graph", "agent", "agents", "workflow", "workflows", "orchestration", "stateful",
         "overview", "definition", "matter", "benefits"),
        (
            "LangGraph models an agent as a graph of nodes connected by edges, with a shared state object.",
            "It is designed for long-running, stateful workflows rather than single prompt-response calls.",
        ),
    ),
    Source(
        "S2", "LangGraph persistence", "LangChain Docs", "https://docs.langchain.com/oss/python/langgraph/persistence",
        ("checkpoint", "checkpoints", "persistence", "memory", "resume", "thread", "sqlite", "recovery", "save",
         "work", "hood", "under", "internals"),
        (
            "A checkpointer saves the graph state after every step, keyed by a thread_id.",
            "Because checkpoints are persisted, a paused or crashed run can resume from the last saved step.",
        ),
    ),
    Source(
        "S3", "LangGraph interrupts (human-in-the-loop)", "LangChain Docs",
        "https://docs.langchain.com/oss/python/langgraph/interrupts",
        ("human", "approval", "interrupt", "interrupts", "review", "loop", "feedback", "hood", "under"),
        (
            "Calling interrupt() pauses the graph and surfaces a value to the caller for human review.",
            "The run resumes by invoking the graph again with Command(resume=...), even from a new process.",
        ),
    ),
    Source(
        "S4", "Multi-agent systems in LangGraph", "LangChain Docs",
        "https://docs.langchain.com/oss/python/langchain/multi-agent",
        ("multi", "multiagent", "supervisor", "planner", "researcher", "writer", "handoff", "collaboration",
         "benefits", "trade"),
        (
            "Multi-agent designs split a task across specialised agents such as a planner, workers and a writer.",
            "Specialised agents keep each prompt small and make failures easier to isolate.",
        ),
    ),
    Source(
        "S5", "pytest documentation", "pytest", "https://docs.pytest.org/en/stable/",
        ("test", "tests", "testing", "pytest", "deterministic", "snapshot", "quality", "evaluate", "students"),
        (
            "Deterministic tests with fixed inputs make agent workflows reproducible in CI.",
            "pytest fixtures and parametrization keep large suites compact.",
        ),
    ),
    Source(
        "S6", "SQLite documentation", "SQLite", "https://www.sqlite.org/docs.html",
        ("sqlite", "database", "storage", "file", "local", "embedded", "trade", "benefits"),
        (
            "SQLite is a serverless, file-based database that needs no separate process.",
            "A single SQLite file is easy to back up, inspect and ship with a student project.",
        ),
    ),
    Source(
        "S7", "Python argparse documentation", "Python Docs", "https://docs.python.org/3/library/argparse.html",
        ("cli", "command", "argparse", "terminal", "interface", "arguments", "tools", "libraries"),
        (
            "argparse builds command-line interfaces with subcommands, help text and validation.",
        ),
    ),
    Source(
        "S8", "Retrieval-augmented generation overview", "LangChain Docs",
        "https://docs.langchain.com/oss/python/deepagents/retrieval",
        ("rag", "retrieval", "citations", "sources", "grounding", "research", "evidence", "pitfalls", "common"),
        (
            "Grounding answers in retrieved sources lets a report cite where each claim came from.",
            "Keeping source IDs alongside findings makes citations traceable.",
        ),
    ),
    Source(
        "S9", "OWASP Top 10 for LLM Applications", "OWASP Foundation",
        "https://genai.owasp.org/llm-top-10/",
        ("security", "llm", "risks", "risk", "pitfalls", "injection", "prompt", "safe", "common"),
        (
            "Prompt injection and excessive agency are listed risks for applications built on language models.",
            "Human approval before consequential actions reduces the impact of unexpected model output.",
        ),
    ),
    Source(
        "S10", "Python typing documentation", "Python Docs", "https://docs.python.org/3/library/typing.html",
        ("typing", "typed", "types", "tools", "libraries", "python", "hints"),
        (
            "TypedDict describes the shape of dictionary state, which suits a shared graph state.",
        ),
    ),
)


def load_corpus(path: str | Path | None = None) -> tuple[Source, ...]:
    """Load a JSON corpus file, or return the bundled default corpus."""
    if path is None:
        return DEFAULT_CORPUS
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        Source(
            id=d["id"], title=d["title"], publisher=d.get("publisher", ""), url=d.get("url", ""),
            keywords=tuple(d.get("keywords", [])), facts=tuple(d.get("facts", [])),
        )
        for d in data
    )


@dataclass
class OfflineCorpusBackend:
    """Deterministic keyword-overlap search over a local corpus. No network, no API key."""

    corpus: tuple[Source, ...] = DEFAULT_CORPUS
    max_sources: int = 3
    fail_times: int = 0
    fail_questions: set[str] = field(default_factory=set)
    permanent_fail_questions: set[str] = field(default_factory=set)
    calls: int = 0
    _failures: dict[str, int] = field(default_factory=dict)

    def search(self, question: str, topic: str) -> list[Source]:
        self.calls += 1
        if question in self.permanent_fail_questions:
            raise PermanentResearchError(f"source unavailable for: {question}")
        if question in self.fail_questions:
            n = self._failures.get(question, 0)
            if n < self.fail_times:
                self._failures[question] = n + 1
                raise TransientResearchError(f"temporary timeout for: {question}")
        # The sub-question itself carries more weight than the shared topic, so
        # different sub-questions surface different sources.
        q_tokens = set(tokenize(question)) - set(tokenize(topic))
        t_tokens = set(tokenize(topic))
        scored = []
        for src in self.corpus:
            keys = set(src.keywords) | set(tokenize(src.title))
            score = 2 * len(q_tokens & keys) + len(t_tokens & keys)
            if score:
                scored.append((-score, src.id, src))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [s for _, _, s in scored[: self.max_sources]]


@dataclass
class CallableLLMProvider:
    """Adapter for a live LLM or search function.

    ``fn(question, topic)`` must return a list of dicts with ``title``, ``url`` and
    optional ``publisher``/``facts``. This keeps the graph independent of any vendor SDK.
    """

    fn: Callable[[str, str], list[dict[str, Any]]]

    def search(self, question: str, topic: str) -> list[Source]:
        out = []
        for i, d in enumerate(self.fn(question, topic), start=1):
            sid = d.get("id") or "L" + hashlib.sha1(d.get("url", str(i)).encode()).hexdigest()[:6]
            out.append(
                Source(sid, d.get("title", "Untitled"), d.get("publisher", ""), d.get("url", ""),
                       tuple(d.get("keywords", [])), tuple(d.get("facts", [])))
            )
        return out


PLAN_TEMPLATES = (
    "What is {topic} and why does it matter?",
    "How does {topic} work under the hood?",
    "What are the main benefits and trade-offs of {topic}?",
    "How can students test and evaluate {topic} in a project?",
    "What are common pitfalls when building {topic}?",
    "Which tools and libraries are commonly used with {topic}?",
)


@dataclass
class RuleBasedPlanner:
    """Deterministic planner: fills templates, and adds a feedback-driven question on revision."""

    templates: tuple[str, ...] = PLAN_TEMPLATES

    def plan(self, topic: str, feedback: str, max_questions: int) -> list[str]:
        topic = " ".join(topic.split())
        qs = [t.format(topic=topic) for t in self.templates[:max_questions]]
        fb = " ".join(feedback.split()).rstrip(".?!")
        if fb:
            extra = f"How does {topic} address this reviewer feedback: {fb}?"
            if len(qs) >= max_questions > 1:
                qs = qs[: max_questions - 1]
            qs.append(extra)
        seen: set[str] = set()
        return [q for q in qs if not (q.lower() in seen or seen.add(q.lower()))]


def clean_topic(topic: str) -> str:
    t = " ".join((topic or "").split())
    if not t:
        raise ValueError("topic must not be empty")
    if len(t) > 200:
        raise ValueError("topic must be 200 characters or fewer")
    return t
