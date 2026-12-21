# LangGraph Multi-Agent Research Workflow (Python)

[![CI](https://github.com/GetProjectsIdea/LangGraph-Multi-Agent-Research-Workflow-Python/actions/workflows/ci.yml/badge.svg)](https://github.com/GetProjectsIdea/LangGraph-Multi-Agent-Research-Workflow-Python/actions/workflows/ci.yml)
![Python 3.10-3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A working **LangGraph** tutorial project: a multi-agent research workflow in Python with a planner, a researcher, a human-approval gate built on `interrupt()`, and a writer. Every step is saved to a **SQLite checkpointer** under a `thread_id`, so a paused run can be approved, revised or rejected later from a completely separate process.

The default planner, research backend and writer are deterministic and offline, so the CLI demo and all tests run without an API key. A small adapter shows how to plug in a live LLM or search provider.

![Architecture](docs/screenshots/architecture.webp)

## How the graph works

```text
START -> planner -> researcher -> human_approval --approve--> writer -> END
                                       ^               |
                                       +----revise-----+
                                                       +--reject--> END
```

| Node | What it does |
| --- | --- |
| `planner` | Splits the topic into structured research sub-questions. On a revision it adds a sub-question driven by the reviewer's feedback. |
| `researcher` | Gathers findings and source citations for each sub-question, retrying temporary failures up to a fixed number of attempts. |
| `human_approval` | Calls `interrupt()` with the findings and pauses. Resumes with `approve`, `revise` (with feedback) or `reject`. |
| `writer` | Turns the approved findings into a cited Markdown report. |

If the revision limit is reached, another `revise` ends the run as rejected. If every sub-question fails, the run ends as failed without asking for review.

## Quick start

```bash
git clone https://github.com/GetProjectsIdea/LangGraph-Multi-Agent-Research-Workflow-Python.git
cd LangGraph-Multi-Agent-Research-Workflow-Python
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### CLI demo

```bash
# 1. Start a run. It plans, researches, then pauses for human approval.
langgraph-research --db demo.sqlite start "LangGraph multi-agent research workflow" --thread demo-1

# 2. Inspect the paused state and the checkpoint history (works from any new terminal)
langgraph-research --db demo.sqlite status --thread demo-1
langgraph-research --db demo.sqlite history --thread demo-1

# 3. Ask for a revision with feedback: the graph loops back to the planner and pauses again
langgraph-research --db demo.sqlite resume --thread demo-1 --decision revise --feedback "discuss security risks"

# 4. Approve: the writer produces the cited report
langgraph-research --db demo.sqlite resume --thread demo-1 --decision approve

# 5. Export the report as Markdown or JSON
langgraph-research --db demo.sqlite export --thread demo-1 --format markdown --out report.md
langgraph-research --db demo.sqlite export --thread demo-1 --format json
```

You can also run it as `python -m langgraph_research ...`.

![CLI demo](docs/screenshots/demo-terminal.webp)

## CLI reference

| Command | Description |
| --- | --- |
| `start TOPIC --thread ID [--max-questions N] [--max-revisions N] [--json]` | Start a research run; stops at the human-approval gate |
| `status --thread ID [--json]` | Show the current checkpoint state, findings and pending review |
| `history --thread ID` | List every checkpoint saved for the thread |
| `resume --thread ID --decision approve\|revise\|reject [--feedback TEXT]` | Resume a paused run with a human decision |
| `export --thread ID --format markdown\|json [--out FILE]` | Export the finished report |
| `list` | List thread ids stored in the checkpoint database |

Global options: `--db PATH` (SQLite checkpoint file) and `--corpus FILE` (custom JSON corpus for the offline backend).

## Use it from Python

```python
from langgraph_research import ResearchWorkflow, build_graph, open_checkpointer

with open_checkpointer("research.sqlite") as saver:
    wf = ResearchWorkflow(build_graph(checkpointer=saver))
    wf.start("LangGraph multi-agent research workflow", "thread-1")   # pauses for approval
    info = wf.resume("thread-1", "approve")
    print(info["report_markdown"])
```

To use a live provider, wrap your search or model call with `CallableLLMProvider` (see [`examples/live_provider.py`](examples/live_provider.py)).

## Tests

The suite has **209 pytest tests** covering state reducers, planners and backends, decision parsing, graph routing, approve/revise/reject paths, the revision limit, bounded retries and permanent failures, SQLite checkpoint persistence across separate graph instances and separate processes, all CLI commands, and golden snapshot tests of the rendered Markdown and JSON reports.

```bash
ruff check src tests
pytest -v
```

Set `UPDATE_SNAPSHOTS=1` to regenerate the files in `tests/snapshots/` after an intentional output change.

![Pytest results](docs/screenshots/pytest-passed.webp)

## Project layout

```text
src/langgraph_research/
├── __init__.py       # Public API
├── __main__.py       # python -m langgraph_research
├── cli.py            # argparse CLI: start, status, history, resume, export, list
├── graph.py          # Graph wiring, SQLite checkpointer, ResearchWorkflow API
├── nodes.py          # planner, researcher, human_approval, writer and routing
├── providers.py      # Offline corpus backend, rule-based planner, live provider adapter
├── report.py         # Cited Markdown report and JSON export
└── state.py          # Shared ResearchState and reducers
examples/live_provider.py
tests/
├── snapshots/        # Golden Markdown/JSON reports
├── test_cli_and_reports.py
├── test_decisions_and_routing.py
├── test_state_and_providers.py
└── test_workflow_and_checkpoints.py
```

## Safe-use notes

- Treat retrieved text and model output as untrusted data; review findings before approving a report.
- Keep API keys for live providers in environment variables, never in the repository or the checkpoint database.
- The checkpoint database stores topics, findings and feedback in plain SQLite; do not put secrets in research topics.

## License

MIT License. See [LICENSE](LICENSE).
