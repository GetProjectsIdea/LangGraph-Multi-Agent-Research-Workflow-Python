from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import TOPIC

from langgraph_research.graph import (
    ResearchWorkflow,
    WorkflowError,
    build_graph,
    open_checkpointer,
    thread_config,
)
from langgraph_research.nodes import InvalidDecision
from langgraph_research.providers import OfflineCorpusBackend, Source

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_graph_nodes_present():
    g = build_graph()
    nodes = set(g.get_graph().nodes)
    assert {"planner", "researcher", "human_approval", "writer"} <= nodes


def test_graph_edges():
    edges = {(e.source, e.target) for e in build_graph().get_graph().edges}
    assert ("__start__", "planner") in edges
    assert ("planner", "researcher") in edges
    assert ("researcher", "human_approval") in edges
    assert ("human_approval", "writer") in edges
    assert ("human_approval", "planner") in edges
    assert ("writer", "__end__") in edges


def test_graph_without_checkpointer_cannot_persist_interrupt():
    # Without a checkpointer the interrupt is surfaced but nothing is saved, so it cannot be resumed.
    g = build_graph()
    result = g.invoke({"topic": TOPIC, "thread_id": "x"})
    assert "__interrupt__" in result
    with pytest.raises(ValueError):
        g.get_state({"configurable": {"thread_id": "x"}})


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_thread_config_rejects_empty(bad):
    with pytest.raises(WorkflowError):
        thread_config(bad)


def test_thread_config_strips():
    assert thread_config(" a ") == {"configurable": {"thread_id": "a"}}


def test_start_pauses_at_approval(workflow):
    info = workflow.start(TOPIC, "t1")
    assert info["phase"] == "awaiting_approval"
    assert info["next"] == ["human_approval"]
    assert info["pending_review"]["type"] == "human_approval"
    assert info["pending_review"]["options"] == ["approve", "revise", "reject"]
    assert len(info["sub_questions"]) == 4
    assert len(info["findings"]) == 4


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6])
def test_start_max_questions(workflow, n):
    info = workflow.start(TOPIC, f"q{n}", max_questions=n)
    assert len(info["sub_questions"]) == n


@pytest.mark.parametrize("n", [0, 7, -1])
def test_start_invalid_max_questions(workflow, n):
    with pytest.raises(WorkflowError):
        workflow.start(TOPIC, "bad", max_questions=n)


def test_start_negative_max_revisions(workflow):
    with pytest.raises(WorkflowError):
        workflow.start(TOPIC, "bad", max_revisions=-1)


@pytest.mark.parametrize("topic", ["", "   ", "x" * 201])
def test_start_invalid_topic(workflow, topic):
    with pytest.raises(ValueError):
        workflow.start(topic, "bad")


def test_start_duplicate_thread(workflow):
    workflow.start(TOPIC, "dup")
    with pytest.raises(WorkflowError, match="already exists"):
        workflow.start(TOPIC, "dup")


def test_status_unknown_thread(workflow):
    with pytest.raises(WorkflowError, match="unknown thread"):
        workflow.status("nope")


def test_history_unknown_thread(workflow):
    with pytest.raises(WorkflowError):
        workflow.history("nope")


def test_approve_completes(workflow):
    workflow.start(TOPIC, "a")
    info = workflow.resume("a", "approve")
    assert info["phase"] == "completed"
    assert info["next"] == []
    assert info["report_markdown"].startswith(f"# Research Report: {TOPIC}")
    assert info["decisions"] == [{"revision": 0, "decision": "approve", "feedback": ""}]


def test_approve_dict_payload(workflow):
    workflow.start(TOPIC, "a")
    assert workflow.resume("a", {"decision": "approve"})["phase"] == "completed"


def test_reject_ends_without_report(workflow):
    workflow.start(TOPIC, "r")
    info = workflow.resume("r", "reject")
    assert info["phase"] == "rejected"
    assert info["report_markdown"] == ""
    assert info["next"] == []


def test_revise_loops_back_and_pauses_again(workflow):
    workflow.start(TOPIC, "v")
    info = workflow.resume("v", "revise", "add security risks")
    assert info["phase"] == "awaiting_approval"
    assert info["revision"] == 1
    assert info["feedback_history"] == ["add security risks"]
    assert "security risks" in info["sub_questions"][-1]["question"]
    assert info["decisions"][0]["decision"] == "revise"


def test_revise_string_form(workflow):
    workflow.start(TOPIC, "v")
    info = workflow.resume("v", "revise: include testing")
    assert info["feedback_history"] == ["include testing"]


def test_revise_then_approve(workflow):
    workflow.start(TOPIC, "v")
    workflow.resume("v", "revise", "add security risks")
    info = workflow.resume("v", "approve")
    assert info["phase"] == "completed"
    assert "## Reviewer Feedback Addressed" in info["report_markdown"]
    assert "security risks" in info["report_markdown"]


def test_multiple_revisions_then_reject(workflow):
    workflow.start(TOPIC, "m", max_revisions=3)
    workflow.resume("m", "revise", "one")
    info = workflow.resume("m", "revise", "two")
    assert info["revision"] == 2 and info["feedback_history"] == ["one", "two"]
    assert workflow.resume("m", "reject")["phase"] == "rejected"


def test_revision_limit_rejects(workflow):
    workflow.start(TOPIC, "lim", max_revisions=1)
    workflow.resume("lim", "revise", "first")
    info = workflow.resume("lim", "revise", "second")
    assert info["phase"] == "rejected"
    assert info["decisions"][-1]["note"] == "revision limit reached"


def test_zero_revisions_allowed(workflow):
    workflow.start(TOPIC, "z", max_revisions=0)
    assert workflow.resume("z", "revise", "please")["phase"] == "rejected"


@pytest.mark.parametrize("decision,feedback", [("revise", None), ("maybe", None), ("", None)])
def test_resume_invalid_decision_keeps_pause(workflow, decision, feedback):
    workflow.start(TOPIC, "inv")
    with pytest.raises(InvalidDecision):
        workflow.resume("inv", decision, feedback)
    assert workflow.status("inv")["phase"] == "awaiting_approval"
    assert workflow.resume("inv", "approve")["phase"] == "completed"


def test_resume_unknown_thread(workflow):
    with pytest.raises(WorkflowError):
        workflow.resume("ghost", "approve")


@pytest.mark.parametrize("first", ["approve", "reject"])
def test_resume_finished_thread_fails(workflow, first):
    workflow.start(TOPIC, "fin")
    workflow.resume("fin", first)
    with pytest.raises(WorkflowError, match="not waiting"):
        workflow.resume("fin", "approve")


def test_threads_are_isolated(workflow):
    workflow.start(TOPIC, "one")
    workflow.start("SQLite storage", "two")
    workflow.resume("one", "approve")
    assert workflow.status("one")["phase"] == "completed"
    assert workflow.status("two")["phase"] == "awaiting_approval"
    assert workflow.status("two")["topic"] == "SQLite storage"


def test_list_threads(workflow):
    workflow.start(TOPIC, "b")
    workflow.start(TOPIC, "a")
    assert workflow.list_threads() == ["a", "b"]


def test_history_steps_for_approval(workflow):
    workflow.start(TOPIC, "h")
    rows = workflow.history("h")
    statuses = [r["status"] for r in rows]
    assert statuses[:4] == [None, "started", "planned", "researched"]
    assert rows[3]["next"] == ["human_approval"] and rows[3]["interrupted"]
    workflow.resume("h", "approve")
    rows = workflow.history("h")
    assert [r["status"] for r in rows][-2:] == ["approved", "completed"]
    assert rows[-1]["next"] == []


def test_history_records_revision_loop(workflow):
    workflow.start(TOPIC, "h")
    workflow.resume("h", "revise", "more")
    statuses = [r["status"] for r in workflow.history("h")]
    assert "revision_requested" in statuses
    assert statuses.count("planned") == 2
    assert sum(r["interrupted"] for r in workflow.history("h")) == 2


def test_history_checkpoint_ids_unique(workflow):
    workflow.start(TOPIC, "h")
    workflow.resume("h", "approve")
    ids = [r["checkpoint_id"] for r in workflow.history("h")]
    assert len(ids) == len(set(ids))


def test_log_messages(workflow):
    workflow.start(TOPIC, "l")
    info = workflow.resume("l", "approve")
    assert info["log"][0].startswith("planner")
    assert info["log"][-1] == "writer: report generated"


def test_checkpoint_file_created(db, workflow):
    workflow.start(TOPIC, "f")
    assert db.exists() and db.stat().st_size > 0


def test_sqlite_tables(db, workflow):
    workflow.start(TOPIC, "f")
    conn = sqlite3.connect(db)
    tables = {r[0] for r in conn.execute("select name from sqlite_master where type='table'")}
    conn.close()
    assert "checkpoints" in tables


def test_open_checkpointer_creates_parent_dirs(tmp_path):
    p = tmp_path / "nested" / "dir" / "cp.sqlite"
    with open_checkpointer(p):
        pass
    assert p.exists()


def _new_workflow(db, backend=None):
    cm = open_checkpointer(db)
    saver = cm.__enter__()
    return cm, ResearchWorkflow(build_graph(backend=backend or OfflineCorpusBackend(), checkpointer=saver))


def test_resume_across_separate_graph_instances(db):
    cm, wf = _new_workflow(db)
    wf.start(TOPIC, "persist")
    cm.__exit__(None, None, None)  # simulate process shutdown
    cm, wf2 = _new_workflow(db)
    assert wf2.status("persist")["phase"] == "awaiting_approval"
    info = wf2.resume("persist", "approve")
    cm.__exit__(None, None, None)
    assert info["phase"] == "completed"
    cm, wf3 = _new_workflow(db)
    assert wf3.status("persist")["report_markdown"] == info["report_markdown"]
    cm.__exit__(None, None, None)


def test_revision_across_separate_instances(db):
    cm, wf = _new_workflow(db)
    wf.start(TOPIC, "p2")
    cm.__exit__(None, None, None)
    cm, wf = _new_workflow(db)
    wf.resume("p2", "revise", "add testing")
    cm.__exit__(None, None, None)
    cm, wf = _new_workflow(db)
    info = wf.resume("p2", "approve")
    cm.__exit__(None, None, None)
    assert info["phase"] == "completed" and info["revision"] == 1


def _cli(db, *args):
    return subprocess.run(
        [sys.executable, "-m", "langgraph_research", "--db", str(db), *args],
        check=False, capture_output=True, text=True, env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"},
    )


def test_resume_in_separate_process(db):
    r = _cli(db, "start", TOPIC, "--thread", "proc")
    assert r.returncode == 0, r.stderr
    r = _cli(db, "status", "--thread", "proc")
    assert "awaiting_approval" in r.stdout
    r = _cli(db, "resume", "--thread", "proc", "--decision", "approve")
    assert r.returncode == 0 and "completed" in r.stdout
    r = _cli(db, "export", "--thread", "proc")
    assert r.stdout.startswith("# Research Report:")


def test_crash_recovery_mid_revision_in_separate_processes(db):
    assert _cli(db, "start", TOPIC, "--thread", "crash").returncode == 0
    assert _cli(db, "resume", "--thread", "crash", "--decision", "revise", "--feedback", "focus on testing").returncode == 0
    r = _cli(db, "history", "--thread", "crash")
    assert "revision_requested" in r.stdout
    r = _cli(db, "resume", "--thread", "crash", "--decision", "approve")
    assert "completed" in r.stdout


def test_all_research_failed_ends_without_review(db):
    b = OfflineCorpusBackend(permanent_fail_questions=set())
    b.permanent_fail_questions = None  # replaced below

    class AlwaysFail:
        def search(self, q, t):
            from langgraph_research.providers import PermanentResearchError

            raise PermanentResearchError("offline")

    with open_checkpointer(db) as saver:
        wf = ResearchWorkflow(build_graph(backend=AlwaysFail(), checkpointer=saver))
        info = wf.start(TOPIC, "fail")
        assert info["phase"] == "failed"
        assert info["pending_review"] is None
        assert len(info["research_errors"]) == 4
        with pytest.raises(WorkflowError, match="not waiting"):
            wf.resume("fail", "approve")


def test_partial_failure_still_asks_human(db):
    qs_fail = {"How does " + TOPIC + " work under the hood?"}
    b = OfflineCorpusBackend(permanent_fail_questions=qs_fail)
    with open_checkpointer(db) as saver:
        wf = ResearchWorkflow(build_graph(backend=b, checkpointer=saver))
        info = wf.start(TOPIC, "partial")
        assert info["phase"] == "awaiting_approval"
        assert len(info["research_errors"]) == 1
        info = wf.resume("partial", "approve")
        assert "## Research Errors" in info["report_markdown"]


def test_transient_failure_recovered_in_graph(db):
    b = OfflineCorpusBackend(fail_times=1, fail_questions={"What is " + TOPIC + " and why does it matter?"})
    with open_checkpointer(db) as saver:
        wf = ResearchWorkflow(build_graph(backend=b, checkpointer=saver))
        info = wf.start(TOPIC, "flaky")
        assert info["findings"][0]["attempts"] == 2
        assert info["research_errors"] == []


def test_custom_planner_is_used(db):
    class OneQ:
        def plan(self, topic, feedback, max_questions):
            return ["Custom question about " + topic]

    with open_checkpointer(db) as saver:
        wf = ResearchWorkflow(build_graph(planner=OneQ(), checkpointer=saver))
        info = wf.start(TOPIC, "cp")
        assert [q["question"] for q in info["sub_questions"]] == ["Custom question about " + TOPIC]


def test_empty_backend_results(db):
    b = OfflineCorpusBackend(corpus=(Source("Z", "zzz", "", "", ("qqqq",)),))
    with open_checkpointer(db) as saver:
        wf = ResearchWorkflow(build_graph(backend=b, checkpointer=saver))
        info = wf.start("unrelated", "empty")
        assert info["phase"] == "awaiting_approval"
        info = wf.resume("empty", "approve")
        assert "No references." in info["report_markdown"]
