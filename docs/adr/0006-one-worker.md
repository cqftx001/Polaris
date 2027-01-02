# 6. One worker per database, and a pool if that is not enough

Changed on 2026-12-30: the pool was added ([PR 53](https://github.com/cqftx001/Polaris/pull/53)). One
worker is still the default.

## Problem

If several processes can take runs, each has to be sure that nobody else works on the same one. That
takes leases, a process that looks for expired ones, and fencing tokens in every write. Polaris is a
personal agent: a run mostly waits for a model, and one process can do that for many runs at a time.
But one process is also one thing that can die, and then everything waits until it is started again.

## Decision

`POLARIS_POOL` chooses between two modes. They exclude each other on one database, by the same
advisory lock: one worker holds it alone, the members of a pool share it.

### `off`, the default: one worker

- One process has the API, the worker and the background work. The queue is in memory, and the
  database is the truth: at the start, runs that were queued or running are taken up again. Those
  that wait for the user go on waiting.
- A PostgreSQL advisory lock makes sure that it is the only one. A second process waits ten
  seconds and gives up.
- The lock is lost if its connection breaks, while the process lives on. So the holder checks it all
  the time and stops its runs at once if it is gone, a successor first waits three
  seconds, and every holder gets a higher **epoch**. The journal rejects writes with an older one,
  and no tool starts without such a write. A tool that had started before can still have its effect.

### `api` and `worker`: a pool

One process is the `api`. It also coordinates: workflows, background work, and it runs runs like the
others. Any number of `worker` processes only run runs.

- **The queue is the `runs` table.** A process with a free slot claims one run with `FOR UPDATE SKIP
  LOCKED`, so processes do not wait for a row that another one is claiming. The same transaction
  checks the limit of the user across all processes, and writes the status, the event, the epoch and
  the lease. The model is called after it.
- **A lease for each run** (30 seconds, renewed every second) takes the place of the one lock. If a
  process dies, its leases run out, and the others claim these runs and go on from the journal.
- **The epoch is the fencing token of the run.** Each claim gets a higher one, so the journal rejects
  a process that was frozen and comes back. It was there already, and the journal, the loop and the
  tools work as before.
- **A run that seems to kill its process** (two expired leases) runs alone in its process, and only
  one such run at a time in the whole pool, so that it cannot take the others with it again and again.

How to start it, all settings and the details are in
[多 Worker 与文档研究](../pool-and-research.zh-CN.md).

## What else was possible

- **Redis Streams with leases**, as in the first plan. The run is in PostgreSQL anyway. With a second
  queue, a run could be in one and not in the other, and something would have to compare them. Now one
  transaction does both, and Redis stays a cache. The price is asking the database every half second.
- **Celery or the like.** It gives a task to somebody again if a worker dies, but knows nothing of
  half-done steps. The journal would still be needed.
- **The pool as the default.** One person rarely needs it, and it brings more processes to start and
  to watch.

## What it costs

With one worker:

- An update means a short break. Runs go on after it.
- Work is limited to one process. For I/O that is a lot, and the slow parts (parsing files, code of
  the user) have processes of their own.
- If the computer is gone, so is Polaris until somebody starts it elsewhere.

With a pool:

- Only the work on runs survives the loss of a process. The `api` is still one process, and so is the
  database.
- The runs of a dead process wait until their leases run out, so up to 30 seconds by default.
- A request that was already sent outside cannot be taken back by an epoch. This is the same as with
  one worker.
- All claims update the one row that counts the epochs, so they take turns for a moment. A process
  that freezes in the middle of a claim keeps its locks and can hold up the others. This is **not
  solved yet**.

## What was measured

With a scripted model and real processes, 1,200 runs, four processes and two of them killed on the
way: all runs succeeded, and the others finished all 8 runs that the dead ones had left, in each of
the three rounds that counted them. The lease was 6 seconds there. Four processes with four slots each
did 3.9 times as many runs per second as one process with four, but one process with 16 slots did 3.3
times as many. So most of the gain comes from more slots, and **the reason for the pool is that it
survives a dead worker, not speed**. The script, the numbers and what was not tested are in
[bench](../../bench/README.zh-CN.md).

## When to change it

If claiming becomes the limit, or the `api` has to survive a crash too. Nobody has measured where the
first of these begins.
