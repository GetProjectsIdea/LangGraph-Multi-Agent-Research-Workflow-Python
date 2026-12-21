"""Render the approved findings as a cited Markdown report (and JSON export)."""

from __future__ import annotations

from typing import Any


def collect_sources(findings: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen: dict[str, dict[str, str]] = {}
    for f in findings:
        for s in f.get("sources", []):
            seen.setdefault(s["id"], s)
    return [seen[k] for k in sorted(seen, key=_source_key)]


def _source_key(sid: str) -> tuple[str, int, str]:
    prefix = sid.rstrip("0123456789")
    num = sid[len(prefix):]
    return (prefix, int(num) if num else 0, sid)


def citation_numbers(findings: list[dict[str, Any]]) -> dict[str, int]:
    return {s["id"]: i for i, s in enumerate(collect_sources(findings), start=1)}


def render_report(state: dict[str, Any]) -> str:
    topic = state.get("topic", "Untitled topic")
    findings = state.get("findings", [])
    nums = citation_numbers(findings)
    lines = [f"# Research Report: {topic}", ""]
    lines += [
        f"- Thread: `{state.get('thread_id', '')}`",
        f"- Revisions requested: {state.get('revision', 0)}",
        f"- Sub-questions answered: {sum(1 for f in findings if f.get('status') == 'ok')} of {len(findings)}",
        "",
        "## Summary",
        "",
    ]
    ok = [f for f in findings if f.get("status") == "ok"]
    if ok:
        lines.append(
            f"This report answers {len(ok)} research sub-question{'s' if len(ok) != 1 else ''} about {topic}, "
            f"citing {len(nums)} source{'s' if len(nums) != 1 else ''}. A human reviewer approved the findings before writing."
        )
    else:
        lines.append(f"No sub-question about {topic} could be answered with sources.")
    lines += ["", "## Findings", ""]
    for f in findings:
        cites = "".join(f"[{nums[s['id']]}]" for s in f.get("sources", []) if s["id"] in nums)
        lines.append(f"### {f['question_id']}. {f['question']}")
        lines.append("")
        lines.append(f"{f['summary']} {cites}".rstrip())
        lines.append("")
    feedback = state.get("feedback_history", [])
    if feedback:
        lines += ["## Reviewer Feedback Addressed", ""]
        lines += [f"{i}. {fb}" for i, fb in enumerate(feedback, start=1)]
        lines.append("")
    errors = state.get("research_errors", [])
    if errors:
        lines += ["## Research Errors", ""]
        lines += [f"- {e}" for e in errors]
        lines.append("")
    lines += ["## References", ""]
    sources = collect_sources(findings)
    if sources:
        for s in sources:
            pub = f" ({s['publisher']})" if s.get("publisher") else ""
            lines.append(f"{nums[s['id']]}. [{s['title']}]({s['url']}){pub}")
    else:
        lines.append("No references.")
    lines.append("")
    return "\n".join(lines)


def export_json(state: dict[str, Any]) -> dict[str, Any]:
    """Structured export of a finished (or paused) run."""
    findings = state.get("findings", [])
    return {
        "topic": state.get("topic"),
        "thread_id": state.get("thread_id"),
        "status": state.get("status"),
        "revision": state.get("revision", 0),
        "sub_questions": state.get("sub_questions", []),
        "findings": findings,
        "decisions": state.get("decisions", []),
        "feedback_history": state.get("feedback_history", []),
        "research_errors": state.get("research_errors", []),
        "sources": collect_sources(findings),
        "report_markdown": state.get("report_markdown", ""),
    }
