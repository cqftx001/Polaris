# 4. Three layers of memory

## Problem

A conversation gets longer than the context of the model. A new one starts with nothing. And what a
user once said may no longer be true, or they want it forgotten.

## Decision

| Layer | What | When it is written |
|---|---|---|
| L1 | The conversation itself, shortened when it gets too long | The question at once, the answers when the run ends. Until then they are in the journal |
| L2 | Episodes: what a part of a conversation was about. Also a note for each day | Before a summary replaces messages, at the end of a session, after 30 quiet minutes. The note when the day is over |
| L3 | Facts about the user, with versions: preferences, circumstances, what they know and do not know | In the background, from episodes |

- **Archive first, then summarise.** If archiving fails, no message is replaced by a summary. Large
  tool results may still be cleared, as they can be read again. A watermark in each session says how
  far it is archived. It moves in the transaction that stores the episode, so nothing is archived
  twice or left out.
- **A new fact can replace an old one** instead of standing beside it. The old version stays as
  history and is not recalled. All changes from an episode are stored at once, and only if no fact
  was added, replaced or forgotten since they were read.
- **Text of others cannot take away what the user said.** From an episode in which a document was
  read, the background neither replaces nor retires a preference or circumstance that the user has
  stated. The new one is stored beside it, tainted, as `remember` does for every kind of fact. What the
  user knows may change in the background: nearly all of it is learned while reading. The price: who
  changes their mind in such a conversation has both until they have the old one forgotten.
- **Forgetting leaves a tombstone.** Only the user takes it back: `remember` cannot in a run that
  has read text of others. The conversation itself, the journal and the rows of the fact stay
  stored, and a run that has already recalled the fact keeps it. The episodes that a fact came from
  still have the words, so without it the background would learn it again. Episodes that mention it
  are written again.
- **Recall is a program, not a tool that the model may forget to use.** Before the first model call:
  words and vectors, fused by rank (RRF), older episodes count less (half after 30 days), similar
  ones come last (MMR). About 1,500 tokens at most. What was recalled is stored with the run, so a
  recovered run sees the same.
- **The tools are for the rest.** The recall may miss something, so the run is also told how much
  more there is and can look for it (`search_memory`, then `read_memory`). The overview has only
  numbers and days:
  a list of titles would cost tokens in every run, and could carry the text of others into it.
- **Pinned facts always come along.** Without a pin, eight preferences and circumstances do, those
  confirmed last, so an important old one could drop out. Only the user pins, at most 8 facts of 650
  tokens, and a pinned fact is never tainted: the table has a check for it. If a conversation makes
  them longer, all of them still come along and share the 650 tokens: the long ones are cut there,
  not in the table.
- **What the user writes wins over what is learned.** An edit is a new version, like every other
  change, and only of the version the user saw. The background does not change it because of a
  conversation that began earlier, as that may be the very thing the user has just corrected. The price: a
  change of mind later in the same conversation is not learned, unless the user says "remember". The
  conversation is the whole session, however many episodes it is archived as.
- **What comes back is still untrusted.** A memory that was made while reading somebody else's text
  taints the run that recalls it (see [ADR 5](0005-taint-rule.md)).

## What else was possible

- **Vectors of all old messages, nothing else.** It finds old statements and new ones alike, and
  cannot say which one holds.
- **Learning facts in the conversation itself.** The user would wait for it.
- **A memory library.** The parts that matter here, versions, tombstones and taint, would have to be
  built around it.

- **Files instead of tables**, as coding agents do: an index that is always loaded, and notes that
  the model opens when it wants. Simple, and easy to edit. But two runs that write at once need
  transactions, and versions, tombstones, taint and users would have to be built on top. Its two good
  ideas are here without the files: look for more when needed, and edit by hand.

## What it costs

- More model calls in the background. For the ten users of the evaluation, with 36 sessions, it was
  98.
- What was said becomes a fact only after a while.
- The model decides what is worth keeping. Limits in the program (at most ten changes for each
  episode, only to facts it was shown) keep a bad answer small.

## How it is checked

E2 asks questions in a new session: 7 of 40 right without a memory, 28 with episodes, 38 with
episodes and facts ([report](../../eval/reports/e2-2-baseline.md); one run, graded by a model). It
was made before the pins, the overview and the tools. `answer --lookup` compares recall, recall with
the tools, and the tools alone: 25 of 39 right, 33 of 40 and 31 of 40, with about 8 times the input
tokens for the two with tools ([report](../../eval/reports/e2-3-lookup-qwen.md)). That speaks for
recall with the tools, but it is one run, graded by the model that answered, and not comparable with
the 38 above, which another model reached.
