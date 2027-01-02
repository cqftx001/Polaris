# 10. Another agent is a tool, and nobody holds a worker while waiting for it

## Problem

Some questions need many passages, of which the answer needs only a few lines. In one conversation all
of them stay in the context, and cost tokens again with every step. Another agent can read them and give
back the conclusion. But it is as slow as any run, can fail like one, and a crash can hit either side.

## Decision

- **Agent as a tool.** One main agent talks to the user and decides step by step whether to answer, to
  call a tool, or to hand over a question. The other agents do not talk to each other or to the user, and
  cannot hand over anything themselves.
- **The other agent is an ordinary run** with a profile, so its journal, recovery, budget and lease are the
  ones that exist. Its id follows from the id of the call.
- **The main run gives its place back.** It is `WAITING`, and not running, until the answer is there. If it
  kept its place, four questions at once would hold all four places, and the runs that they wait for
  would never start.
- **The call, the wait and the new run are one transaction**, so there is no run without a call and no wait
  without a run.
- **One function decides the outcome** (`settle`), under the lock of the main run and then of the other
  one. It is called when the other run ends, and by a scan for what is still open (`settled_at IS NULL`).
  So a lost notice only costs time, and a second one changes nothing.
- **The time it ended counts**, not the time somebody noticed. Done in time but seen late is a success.
- **Cancelling goes down, never up.** A cancelled question stops its agents; before its first request to
  the model each agent looks whether someone still wants its answer. If an agent fails, the
  question goes on without it.
- **The budget is shared.** Each agent gets a part of what is left, and 40,000 tokens stay for the main
  agent. Before each request of an agent, its size is estimated: the answer may only be as long as
  what is left allows. If there is probably no room for another request after it, it gets no tools, so
  that the agent answers with what it has. What it has really used is counted once, when it has ended.
- **It can only read, and it asks nobody.** A definition with a tool that writes or sends is refused
  when the server starts. What would need an approval is refused. The main run is tainted afterwards,
  see [ADR 5](0005-taint-rule.md).
- **One answer cannot block the others.** If an answer cannot be read or stored, the main run gets a
  fixed sentence that says so, and goes on.
- **A program checks the evidence.** The answer has a fixed form. Marks of passages that the agent was not
  shown are removed. The main agent gets the stored text of the others, which makes them citable.
- **Changes wait for the result.** If the model asks in one step for an agent and then for something
  that changes data, the second call is not made: it was asked for without knowing the answer.

## What else was possible

- **LangGraph for all of it.** It fits work whose stages are known before. Here the model decides after each
  step, which is what the [loop](0001-own-loop-and-langgraph.md) does.
- **Wait inside the tool.** Much simpler, but it holds a worker, and a restart would lose the wait.
- **Agents that talk to each other.** More freedom, more tokens, and nobody can say who is responsible
  for the answer.

## What it costs

- One more status, in the database, the API and the page.
- A short question gets slower if the model hands it over without need. The description of the tool is all
  that prevents it.
- Agents of one step run one after the other for now.
- The sizes are estimates, and a request that is repeated after a network error or a crash can take
  some tokens more than the part. The daily limit counts those too.
- A cancelled question stops an agent at once. If the process dies in that moment, the next scan does,
  and the agent may make one more request until then.
- Whether the answers get better is not measured yet, so it is off by default.
