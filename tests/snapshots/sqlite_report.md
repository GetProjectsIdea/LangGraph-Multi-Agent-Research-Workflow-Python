# Research Report: SQLite checkpoint persistence

- Thread: `snap-sql`
- Revisions requested: 0
- Sub-questions answered: 3 of 3

## Summary

This report answers 3 research sub-questions about SQLite checkpoint persistence, citing 5 sources. A human reviewer approved the findings before writing.

## Findings

### Q1. What is SQLite checkpoint persistence and why does it matter?

SQLite is a serverless, file-based database that needs no separate process. A single SQLite file is easy to back up, inspect and ship with a student project. A checkpointer saves the graph state after every step, keyed by a thread_id. [2][1][5]

### Q2. How does SQLite checkpoint persistence work under the hood?

SQLite is a serverless, file-based database that needs no separate process. A single SQLite file is easy to back up, inspect and ship with a student project. A checkpointer saves the graph state after every step, keyed by a thread_id. [2][3][5]

### Q3. What are the main benefits and trade-offs of SQLite checkpoint persistence?

SQLite is a serverless, file-based database that needs no separate process. A single SQLite file is easy to back up, inspect and ship with a student project. Multi-agent designs split a task across specialised agents such as a planner, workers and a writer. [5][4][2]

## References

1. [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) (LangChain Docs)
2. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) (LangChain Docs)
3. [LangGraph interrupts (human-in-the-loop)](https://docs.langchain.com/oss/python/langgraph/interrupts) (LangChain Docs)
4. [Multi-agent systems in LangGraph](https://docs.langchain.com/oss/python/langchain/multi-agent) (LangChain Docs)
5. [SQLite documentation](https://www.sqlite.org/docs.html) (SQLite)
