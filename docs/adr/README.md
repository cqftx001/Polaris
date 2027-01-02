# Decision records

Why Polaris is built the way it is. Each record says what the problem was, what was decided, what
else was possible, and what it costs.

1. [An agent loop of our own, and LangGraph only for workflows](0001-own-loop-and-langgraph.md)
2. [Store the answer of the model before anything follows from it](0002-execution-journal.md)
3. [Tools declare what they can do, and unknown outcomes go to the user](0003-tools-and-retries.md)
4. [Three layers of memory](0004-three-layers-of-memory.md)
5. [A taint rule on top of the whitelist](0005-taint-rule.md)
6. [One worker per database, and a pool if that is not enough](0006-one-worker.md)
7. [What belongs in the base, and what in a plugin](0007-base-and-plugins.md)
8. [Daily tokens: set aside first, count afterwards](0008-daily-tokens.md)
9. [Skills learned from runs: tried before you see them, used only after you agree](0009-learned-skills.md)
10. [Another agent is a tool, and nobody holds a worker while waiting for it](0010-agents-as-tools.md)
