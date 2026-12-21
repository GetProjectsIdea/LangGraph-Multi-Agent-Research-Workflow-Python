"""Command-line interface: ``python -m langgraph_research <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .graph import ResearchWorkflow, WorkflowError, build_graph, open_checkpointer
from .nodes import InvalidDecision
from .providers import OfflineCorpusBackend, load_corpus
from .report import export_json

DEFAULT_DB = "research_checkpoints.sqlite"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="langgraph-research",
        description="Multi-agent research workflow in LangGraph with SQLite checkpoints and human approval.",
    )
    p.add_argument("--db", default=DEFAULT_DB, help=f"SQLite checkpoint file (default: {DEFAULT_DB})")
    p.add_argument("--corpus", default=None, help="optional JSON corpus for the offline research backend")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("start", help="start a research run; pauses at the human approval gate")
    s.add_argument("topic")
    s.add_argument("--thread", required=True, help="thread_id for this run")
    s.add_argument("--max-questions", type=int, default=4)
    s.add_argument("--max-revisions", type=int, default=2)
    s.add_argument("--json", action="store_true")

    for name, help_text in (("status", "show the current checkpoint state"), ("history", "list checkpoint history")):
        x = sub.add_parser(name, help=help_text)
        x.add_argument("--thread", required=True)
        if name == "status":
            x.add_argument("--json", action="store_true")

    r = sub.add_parser("resume", help="resume a paused run with a human decision")
    r.add_argument("--thread", required=True)
    r.add_argument("--decision", required=True, choices=["approve", "revise", "reject"])
    r.add_argument("--feedback", default=None, help="required for --decision revise")
    r.add_argument("--json", action="store_true")

    e = sub.add_parser("export", help="export the report as Markdown or JSON")
    e.add_argument("--thread", required=True)
    e.add_argument("--format", choices=["markdown", "json"], default="markdown")
    e.add_argument("--out", default=None, help="write to this file instead of stdout")

    sub.add_parser("list", help="list thread ids stored in the checkpoint database")
    return p


def _print_status(info: dict[str, Any], out) -> None:
    print(f"Thread:   {info['thread_id']}", file=out)
    print(f"Topic:    {info['topic']}", file=out)
    print(f"Phase:    {info['phase']}", file=out)
    print(f"Revision: {info['revision']}", file=out)
    print(f"Next:     {', '.join(info['next']) or '-'}", file=out)
    if info["sub_questions"]:
        print("Sub-questions:", file=out)
        for sq in info["sub_questions"]:
            print(f"  {sq['id']}. {sq['question']}", file=out)
    if info["pending_review"]:
        print("Review request (approve / revise / reject):", file=out)
        for f in info["pending_review"]["findings"]:
            srcs = ", ".join(f["sources"]) or "no sources"
            print(f"  {f['id']}. {f['question']}  [{srcs}]", file=out)
            print(f"      {f['summary']}", file=out)
        if info["pending_review"].get("research_errors"):
            print("  Errors: " + "; ".join(info["pending_review"]["research_errors"]), file=out)
    if info["decisions"]:
        print("Decisions:", file=out)
        for d in info["decisions"]:
            fb = f" ({d['feedback']})" if d.get("feedback") else ""
            note = f" [{d['note']}]" if d.get("note") else ""
            print(f"  revision {d['revision']}: {d['decision']}{fb}{note}", file=out)
    if info["report_markdown"]:
        print("Report:   ready (use the export command)", file=out)


def _jsonable(info: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in info.items() if k != "values"}


def run(argv: Sequence[str] | None = None, out=None, err=None) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        backend = OfflineCorpusBackend(corpus=load_corpus(args.corpus))
        with open_checkpointer(args.db) as saver:
            wf = ResearchWorkflow(build_graph(backend=backend, checkpointer=saver))
            if args.command == "start":
                info = wf.start(args.topic, args.thread, args.max_questions, args.max_revisions)
                if args.json:
                    print(json.dumps(_jsonable(info), indent=2), file=out)
                else:
                    print(f"Started research on '{info['topic']}'.", file=out)
                    _print_status(info, out)
                    if info["phase"] == "awaiting_approval":
                        print(f"Paused. Resume with: langgraph-research --db {args.db} resume --thread "
                              f"{args.thread} --decision approve", file=out)
                return 0
            if args.command == "resume":
                info = wf.resume(args.thread, args.decision, args.feedback)
                if args.json:
                    print(json.dumps(_jsonable(info), indent=2), file=out)
                else:
                    print(f"Resumed with decision: {args.decision}", file=out)
                    _print_status(info, out)
                return 0
            if args.command == "status":
                info = wf.status(args.thread)
                if args.json:
                    print(json.dumps(_jsonable(info), indent=2), file=out)
                else:
                    _print_status(info, out)
                return 0
            if args.command == "history":
                rows = wf.history(args.thread)
                print(f"{'step':>4}  {'status':<20} {'next':<16} checkpoint_id", file=out)
                for r in rows:
                    nxt = ",".join(r["next"]) or "-"
                    flag = " (interrupt)" if r["interrupted"] else ""
                    step = r["step"] if r["step"] is not None else "-"
                    print(f"{step!s:>4}  {r['status'] or '-'!s:<20} {nxt:<16} {r['checkpoint_id']}{flag}", file=out)
                return 0
            if args.command == "export":
                info = wf.status(args.thread)
                if args.format == "markdown":
                    if not info["report_markdown"]:
                        raise WorkflowError(f"no report yet for thread {args.thread} (phase: {info['phase']})")
                    text = info["report_markdown"]
                else:
                    text = json.dumps(export_json(info["values"]), indent=2, ensure_ascii=False) + "\n"
                if args.out:
                    Path(args.out).write_text(text, encoding="utf-8")
                    print(f"Wrote {args.format} export to {args.out}", file=out)
                else:
                    out.write(text)
                return 0
            if args.command == "list":
                for t in wf.list_threads():
                    print(t, file=out)
                return 0
    except (WorkflowError, InvalidDecision, ValueError) as exc:
        print(f"error: {exc}", file=err)
        return 2
    return 1


def main() -> None:
    raise SystemExit(run())
