# 1. An agent loop of our own, and LangGraph only for workflows

## Problem

Polaris does two kinds of work. In a conversation the model decides what comes next, and nobody
knows beforehand how many steps it takes. Studying a lecture or researching a question has fixed
stages: some at the same time, some repeated, some that wait for the user for days.

## Decision

- **The agent loop is ours** (`core/loop.py`): call the model, run the tools it asks for, repeat. It
  has budgets, cancelling, compaction and permissions.
- **LangGraph runs the workflows**: which stage comes next, branches at the same time (`Send`),
  questions to the user (`interrupt`), and the state between the stages.
- **A node never calls a model by itself.** It starts a run of the agent loop. So a researcher in a
  workflow has the same journal, permissions, budgets and recovery as a conversation.

There are two states now, so the border between them has to be clear. LangGraph keeps where the
workflow is. The journal keeps what the runs have done. They meet in the id of the run: it is
computed from the place in the workflow (UUIDv5 of thread, node, item, attempt, and the call if a
node makes several). LangGraph runs a
node again from its first line after a crash or an interrupt. The node computes the same id, finds
the run, and gets the stored result instead of doing the work twice.

## What else was possible

- **LangGraph for everything**, with its ready-made agent. Its checkpoints are written after a node.
  If the process dies between the answer of the model and that checkpoint, the model is asked again
  and may say something else, after a tool has already run. Asking for approval inside a step and
  the rules for unknown outcomes would have to be built around it.
- **Our own code for workflows too.** Branches, joins and durable questions are exactly what
  LangGraph does well.

## What it costs

- Two mechanisms to understand, and a rule that everybody who writes a node has to know: read what
  is done, do not do it again.
- LangGraph has traps of its own. It stores the results of a stage and the checkpoint after it
  separately, and `StateSnapshot.next` is empty if the process dies between the two. That looks
  like the end. A test that kills the process at every write found it.
- Retries of business logic, such as another exercise, need a new `attempt` or item in the state.
  With the same id they would only get the old result.
