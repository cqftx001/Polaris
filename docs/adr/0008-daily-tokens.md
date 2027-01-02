# 8. Daily tokens: set aside first, count afterwards

## Problem

Every run has a budget, but nobody stopped a hundred runs in a row, and the work of the memory in
the background was in no budget at all. What a call takes is only known when it has ended. So a
check before the call that looks at what was used so far lets several calls at the same time pass
together.

## Decision

- **One gate.** All calls to the chat model go through `ModelGateway`, so the check is there: for
  answers, workflows, compaction and the memory. A call that does not say who pays is an error.
- **Set aside, then count.** Before a request, its estimated input and an allowance for the answer
  are set aside. Afterwards they are replaced by what the provider reports. This is how a shop
  reserves stock for an order that is not paid yet.
- **The allowance is the limit of the answer.** It is sent to the model as `max_tokens` (16,000 by
  default, less if the request asks for less), so an answer cannot take more than what was set aside for it.
- **The check and the change are one `UPDATE`**, with `used + held + estimate <= limit` in its
  `WHERE`. PostgreSQL locks the row and looks at the condition again, so requests at the same time
  cannot pass together. No lock is held during the call.
- **A row for each request** (`model_calls`) next to the sums (`token_days`). Its id makes counting
  idempotent, and the sums can be checked against the rows.
- **Each attempt is a request.** Only one that the model has certainly not worked on takes nothing:
  refused with a 4xx, or never sent. One that breaks off, times out, ends with a 5xx,
  or that the user stops, is counted by an estimate: the provider may have read the input and does
  not say what it bills.
- **One count for the day and for the run.** The gateway counts each attempt once and gives the same
  number to the ledger and to the budget of the run, also if there is no answer in the end. A
  failed attempt is only repeated if the run has budget left after it.
- **The ledger is written to the end**, also if the user stops the run at that moment. It has 10
  seconds for that. If the database does not answer, the next start counts the call.
- **After a crash**, the new process counts what the dead one had set aside as used in full. If that
  one was only slow and reports later, its number replaces the guess.
- **When nothing is left**, a run ends with `budget:daily_tokens`. A workflow asks whether to go on
  and keeps its state, so it can be continued the next day. The work that is done again gets only
  what the earlier attempts have left of its budget.

## What else was possible

- **Only count, and check before a run starts.** Much simpler, but one research can start several
  runs at once, and each of them would see the same free tokens.
- **Redis with `INCRBY` or a Lua script.** Faster, but a call to a model takes seconds, so two short
  transactions do not matter. Redis is only a cache here, and may lose its data.
- **A token bucket.** It limits the speed. The question here is how much a day may cost.

## What it costs

- Two short transactions for each request to the model.
- Near the limit, a call can be refused that would just have fitted, because the estimate is rather
  too high.
- An answer of more than 16,000 tokens is cut off, unless the setting is changed.
- The limit is not exact. The input is an estimate, and with some models `max_tokens` does not count
  the thoughts before the answer. What was used is counted in full, so the last calls of a day can
  go over by the difference.
- An outage of the provider can cost tokens of the day that it never billed: up to three attempts
  with the estimated input each.
