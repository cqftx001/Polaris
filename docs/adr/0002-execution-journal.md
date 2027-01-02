# 2. Store the answer of the model before anything follows from it

## Problem

A run can take minutes, costs money, and changes things. The process can die at any moment. If it
starts again from the beginning, the model may decide differently: the first time it sent one
message, the second time another one, and both were sent.

## Decision

An execution journal in PostgreSQL (`core/journal.py`):

- **A response is one transaction**: all of it together with the tool calls it asks for. Only then
  does a tool start. Each call has transactions of its own after that.
- **A tool call has a state** (pending, running, succeeded, failed, unknown ...) that is changed
  before and after the call.
- **Every change of a run or a call that a client has to see appends an event** in the same
  transaction. Clients read these events (SSE), so what they see is what is stored. The row of the
  run is locked first, so the numbers of the events have no gaps, and nobody can miss a smaller
  number that is committed later.
- After a crash the loop reads the journal and goes on. An answer that is stored is never asked for
  again.

An answer that was not stored yet is lost and asked for again. No tool had started, so all it costs
is the tokens. If the client had seen some of its text, it gets `text_reset` and drops that.

## What else was possible

- **Only store the messages at the end of a run.** Simple, but then a crash costs the whole run, and
  nobody knows what its tools have done.
- **Event sourcing**, with the events as the only truth. Every question about the present state
  would mean replaying them. Here both are written together, and the tables with the present state
  are what recovery reads.
- **A workflow engine such as Temporal.** It solves this and more, but is another service to run,
  and the interesting part of this project would be somebody else's code.

## What it costs

- At least two or three small transactions for each step. Next to a model call of some seconds that
  does not matter.
- The text of a stream is stored in portions, not every token, or the journal would be the
  bottleneck.
- A migration for every change of what is stored, and old runs have to stay readable.

## How it is checked

`test_crash.py` kills the process before and after every commit, and before every commit of the
recovery itself. The model is asked exactly for what was not stored.
