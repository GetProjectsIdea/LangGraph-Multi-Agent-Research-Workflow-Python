# Research Report: LangGraph multi-agent research workflow

- Thread: `snap-approve`
- Revisions requested: 0
- Sub-questions answered: 4 of 4

## Summary

This report answers 4 research sub-questions about LangGraph multi-agent research workflow, citing 6 sources. A human reviewer approved the findings before writing.

## Findings

### Q1. What is LangGraph multi-agent research workflow and why does it matter?

LangGraph models an agent as a graph of nodes connected by edges, with a shared state object. Multi-agent designs split a task across specialised agents such as a planner, workers and a writer. It is designed for long-running, stateful workflows rather than single prompt-response calls. [1][4][2]

### Q2. How does LangGraph multi-agent research workflow work under the hood?

LangGraph models an agent as a graph of nodes connected by edges, with a shared state object. A checkpointer saves the graph state after every step, keyed by a thread_id. Because checkpoints are persisted, a paused or crashed run can resume from the last saved step. [2][3][1]

### Q3. What are the main benefits and trade-offs of LangGraph multi-agent research workflow?

Multi-agent designs split a task across specialised agents such as a planner, workers and a writer. LangGraph models an agent as a graph of nodes connected by edges, with a shared state object. Specialised agents keep each prompt small and make failures easier to isolate. [4][1][6]

### Q4. How can students test and evaluate LangGraph multi-agent research workflow in a project?

LangGraph models an agent as a graph of nodes connected by edges, with a shared state object. Multi-agent designs split a task across specialised agents such as a planner, workers and a writer. Deterministic tests with fixed inputs make agent workflows reproducible in CI. [5][1][4]

## References

1. [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) (LangChain Docs)
2. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) (LangChain Docs)
3. [LangGraph interrupts (human-in-the-loop)](https://docs.langchain.com/oss/python/langgraph/interrupts) (LangChain Docs)
4. [Multi-agent systems in LangGraph](https://docs.langchain.com/oss/python/langchain/multi-agent) (LangChain Docs)
5. [pytest documentation](https://docs.pytest.org/en/stable/) (pytest)
6. [SQLite documentation](https://www.sqlite.org/docs.html) (SQLite)
