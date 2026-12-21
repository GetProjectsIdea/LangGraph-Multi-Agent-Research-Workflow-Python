"""Optional: plug a live search or LLM function into the research backend.

The core package never calls the network. This example shows the adapter shape;
replace `my_live_search` with a function that calls your search API or asks a
chat model for sources and returns a list of dicts.

    from langgraph_research.graph import ResearchWorkflow, build_graph, open_checkpointer
    from langgraph_research.providers import CallableLLMProvider

    backend = CallableLLMProvider(my_live_search)
    with open_checkpointer("live.sqlite") as saver:
        wf = ResearchWorkflow(build_graph(backend=backend, checkpointer=saver))
        print(wf.start("LangGraph checkpoints", "live-1")["phase"])
"""

from __future__ import annotations


def my_live_search(question: str, topic: str) -> list[dict]:
    """Return sources for one sub-question. Replace this stub with a real call."""
    return [
        {
            "title": f"Example source for: {question}",
            "url": "https://docs.langchain.com/oss/python/langgraph/overview",
            "publisher": "Example",
            "facts": [f"{topic}: replace this stub with results from your provider."],
        }
    ]
