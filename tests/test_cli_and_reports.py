from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from conftest import TOPIC

from langgraph_research.cli import build_parser, run
from langgraph_research.report import (
    citation_numbers,
    collect_sources,
    export_json,
    render_report,
)

SNAP = Path(__file__).parent / "snapshots"
UPDATE = os.environ.get("UPDATE_SNAPSHOTS") == "1"


def cli(db, *args):
    out, err = io.StringIO(), io.StringIO()
    code = run(["--db", str(db), *args], out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize("cmd", ["start", "status", "history", "resume", "export", "list"])
def test_parser_knows_commands(cmd):
    assert cmd in build_parser().format_help()


def test_parser_rejects_unknown_decision(db):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["resume", "--thread", "x", "--decision", "maybe"])


def test_cli_start_text(db):
    code, out, _ = cli(db, "start", TOPIC, "--thread", "c1")
    assert code == 0
    assert "awaiting_approval" in out and "Review request" in out and "Paused" in out


def test_cli_start_json(db):
    code, out, _ = cli(db, "start", TOPIC, "--thread", "c1", "--json")
    data = json.loads(out)
    assert code == 0 and data["phase"] == "awaiting_approval" and "values" not in data


def test_cli_start_options(db):
    _, out, _ = cli(db, "start", TOPIC, "--thread", "c1", "--max-questions", "2", "--max-revisions", "1", "--json")
    assert len(json.loads(out)["sub_questions"]) == 2


@pytest.mark.parametrize("topic", ["", "  "])
def test_cli_start_bad_topic(db, topic):
    code, _, err = cli(db, "start", topic, "--thread", "c")
    assert code == 2 and "error:" in err


def test_cli_duplicate_thread(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, _, err = cli(db, "start", TOPIC, "--thread", "c1")
    assert code == 2 and "already exists" in err


def test_cli_status_unknown(db):
    code, _, err = cli(db, "status", "--thread", "ghost")
    assert code == 2 and "unknown thread" in err


def test_cli_status_json(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, out, _ = cli(db, "status", "--thread", "c1", "--json")
    assert code == 0 and json.loads(out)["thread_id"] == "c1"


def test_cli_history(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, out, _ = cli(db, "history", "--thread", "c1")
    assert code == 0 and "checkpoint_id" in out and "(interrupt)" in out


def test_cli_approve_and_export_markdown(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, out, _ = cli(db, "resume", "--thread", "c1", "--decision", "approve")
    assert code == 0 and "completed" in out and "Report:   ready" in out
    code, out, _ = cli(db, "export", "--thread", "c1")
    assert code == 0 and out.startswith(f"# Research Report: {TOPIC}")


def test_cli_resume_json(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    _, out, _ = cli(db, "resume", "--thread", "c1", "--decision", "reject", "--json")
    assert json.loads(out)["phase"] == "rejected"


def test_cli_revise_requires_feedback(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, _, err = cli(db, "resume", "--thread", "c1", "--decision", "revise")
    assert code == 2 and "feedback" in err


def test_cli_revise_with_feedback(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, out, _ = cli(db, "resume", "--thread", "c1", "--decision", "revise", "--feedback", "add testing")
    assert code == 0 and "revision 0: revise (add testing)" in out


def test_cli_resume_finished(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    cli(db, "resume", "--thread", "c1", "--decision", "approve")
    code, _, err = cli(db, "resume", "--thread", "c1", "--decision", "approve")
    assert code == 2 and "not waiting" in err


def test_cli_export_before_report(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, _, err = cli(db, "export", "--thread", "c1")
    assert code == 2 and "no report yet" in err


def test_cli_export_json(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    cli(db, "resume", "--thread", "c1", "--decision", "approve")
    code, out, _ = cli(db, "export", "--thread", "c1", "--format", "json")
    data = json.loads(out)
    assert code == 0 and data["status"] == "completed" and data["report_markdown"]


def test_cli_export_paused_json_allowed(db):
    cli(db, "start", TOPIC, "--thread", "c1")
    code, out, _ = cli(db, "export", "--thread", "c1", "--format", "json")
    assert code == 0 and json.loads(out)["status"] == "researched"


def test_cli_export_to_file(db, tmp_path):
    cli(db, "start", TOPIC, "--thread", "c1")
    cli(db, "resume", "--thread", "c1", "--decision", "approve")
    target = tmp_path / "report.md"
    code, out, _ = cli(db, "export", "--thread", "c1", "--out", str(target))
    assert code == 0 and "Wrote markdown" in out and target.read_text().startswith("# Research Report")


def test_cli_list(db):
    cli(db, "start", TOPIC, "--thread", "b")
    cli(db, "start", TOPIC, "--thread", "a")
    code, out, _ = cli(db, "list")
    assert code == 0 and out.split() == ["a", "b"]


def test_cli_custom_corpus(db, tmp_path):
    c = tmp_path / "corpus.json"
    c.write_text(json.dumps([{"id": "C1", "title": "Custom langgraph", "keywords": ["langgraph"], "facts": ["Custom fact."]}]))
    o = io.StringIO()
    code = run(["--db", str(db), "--corpus", str(c), "start", TOPIC, "--thread", "cc", "--json"], out=o, err=io.StringIO())
    assert code == 0
    findings = json.loads(o.getvalue())["findings"]
    assert all(s["id"] == "C1" for f in findings for s in f["sources"])
    assert "Custom fact." in findings[0]["summary"]


# ---------- report rendering ----------

F = [
    {"question_id": "Q1", "question": "Q one?", "summary": "First.", "sources": [{"id": "S2", "title": "B", "publisher": "P", "url": "https://b"}, {"id": "S1", "title": "A", "publisher": "", "url": "https://a"}], "status": "ok"},
    {"question_id": "Q2", "question": "Q two?", "summary": "Second.", "sources": [{"id": "S10", "title": "C", "publisher": "P", "url": "https://c"}, {"id": "S2", "title": "B", "publisher": "P", "url": "https://b"}], "status": "ok"},
]


def test_collect_sources_unique_and_sorted():
    assert [s["id"] for s in collect_sources(F)] == ["S1", "S2", "S10"]


def test_citation_numbers():
    assert citation_numbers(F) == {"S1": 1, "S2": 2, "S10": 3}


def test_render_report_basic():
    md = render_report({"topic": "T", "thread_id": "t", "findings": F})
    assert md.startswith("# Research Report: T")
    assert "First. [2][1]" in md and "Second. [3][2]" in md
    assert "1. [A](https://a)\n" in md
    assert "citing 3 sources" in md


def test_render_report_singular():
    md = render_report({"topic": "T", "findings": [dict(F[0], sources=[F[0]["sources"][1]])]})
    assert "answers 1 research sub-question about" in md and "citing 1 source." in md


def test_render_report_no_sources():
    md = render_report({"topic": "T", "findings": [{"question_id": "Q1", "question": "q", "summary": "s", "sources": [], "status": "empty"}]})
    assert "No references." in md and "No sub-question about T" in md


def test_render_report_feedback_and_errors():
    md = render_report({"topic": "T", "findings": F, "feedback_history": ["fb1", "fb2"], "research_errors": ["Q3: bad"]})
    assert "## Reviewer Feedback Addressed" in md and "2. fb2" in md
    assert "## Research Errors" in md and "- Q3: bad" in md


def test_render_report_empty_state():
    md = render_report({})
    assert md.startswith("# Research Report: Untitled topic")


def test_export_json_fields():
    d = export_json({"topic": "T", "findings": F, "status": "completed"})
    assert set(d) >= {"topic", "thread_id", "status", "findings", "sources", "report_markdown"}
    assert len(d["sources"]) == 3


# ---------- golden / snapshot tests ----------

def check_snapshot(name, text):
    path = SNAP / name
    if UPDATE or not path.exists():
        path.write_text(text)
    assert path.read_text() == text


def _finished(db, thread, decisions):
    cli(db, "start", TOPIC, "--thread", thread)
    for d in decisions:
        args = ["resume", "--thread", thread, "--decision", d[0]]
        if len(d) > 1:
            args += ["--feedback", d[1]]
        cli(db, *args)
    return cli(db, "export", "--thread", thread)[1]


def test_snapshot_approved_report(db):
    check_snapshot("approved_report.md", _finished(db, "snap-approve", [("approve",)]))


def test_snapshot_revised_report(db):
    check_snapshot("revised_report.md", _finished(db, "snap-revise", [("revise", "discuss security risks"), ("approve",)]))


def test_snapshot_sqlite_topic_report(db):
    cli(db, "start", "SQLite checkpoint persistence", "--thread", "snap-sql", "--max-questions", "3")
    cli(db, "resume", "--thread", "snap-sql", "--decision", "approve")
    check_snapshot("sqlite_report.md", cli(db, "export", "--thread", "snap-sql")[1])


def test_snapshot_json_export(db):
    _finished(db, "snap-json", [("approve",)])
    check_snapshot("approved_export.json", cli(db, "export", "--thread", "snap-json", "--format", "json")[1])


def test_reports_are_deterministic_across_threads(db):
    a = _finished(db, "d1", [("approve",)])
    b = _finished(db, "d2", [("approve",)])
    assert a.replace("d1", "X") == b.replace("d2", "X")
