# 9. Skills learned from runs: tried before you see them, used only after you agree

## Problem

A user asks for the same kind of work again and again, and corrects the same things. The journal has
all of it: requests, tool calls, and what the user wrote next. A skill made from this saves the
corrections. But a skill counts as text of the user and is in every later conversation, so a bad one
does more harm than a bad answer, and one that was written by a web page would get around the
[taint rule](0005-taint-rule.md).

## Decision

```text
runs with the same tools -> draft -> checks -> trial -> you decide -> active -> uses are counted
```

- **Material** is what worked: runs that succeeded, with at least two successful tool calls, from
  conversations that are over. Three runs with the same set of tools start an attempt. What the user
  wrote next is shown to the model too, as it may be a correction. The model sees six runs at a time,
  the new ones first. Only those that it has seen count as looked at; the rest has its turn later.
  "Nothing to learn" is an answer. No usable answer is none: then these runs have their turn again
  after 1, 2, 4 and more days, until they are 30 days old. If a request is too long for the model, it
  gets less history and then fewer runs. So does one that would take more than the context of the
  model or half of the daily tokens, by the estimate of the ledger, before it is sent. The size decides
  this and not the day: if there are no tokens left today, the work pauses, and a shorter request is no
  way around that. The checks of the program always see all versions.
- **Tainted runs are left out**, and so is a correction whose run is tainted. The skill would
  otherwise turn untrusted text into trusted text.
- **Checks by a program come first**, because they cost nothing: enough examples from different
  conversations, no duplicate of a skill or of one that was rejected, and only tools that these runs
  have used, in the text, the description and what the model declares. A draft that fails is stored
  with the reason and does not bother the user. An improvement may be like its rejected
  predecessors in its description, but not have the same text.
- **The trial comes before the question**, so the user decides with numbers. Three new tasks run
  with and without the draft, as normal runs with their own small budget. The model that writes the
  tasks does not see the draft, and the one that grades is not told which side an answer is from.
  An improvement is compared with the version that it improves.
- **The conditions of a trial are fixed when it begins** (`conditions_json`): the version that it is
  compared with, the other skills that are active, and a hash of all else that its runs depend on:
  the model with its address, thinking and longest answer, the rules, limits and hooks, the tools and
  whether they are simulated, the server's own skills, how answers are graded, and which tools the
  permissions of the user let a trial use. That is what the permission check itself says about each
  tool of the trial, with rules for a whole MCP server and `load_skill`, so a rule that changes nothing
  there does not count. No key goes into it. What the user enables meanwhile changes nothing. If the hash is
  another one, the answers so far are dropped and the same tasks begin again.
- **Both sides have the same other skills.** The list of the skills has a limit, and the draft may
  take more of it than its base, or than nothing. So other skills are only in the trial if they fit
  beside the larger of the two. Those that do not are left out on both sides, and the page names them.
  Without room for the draft itself there is no trial.
- **The trial changes nothing outside.** Tools that change something or send data out are replaced
  by ones that only say so. Nobody is asked for an approval.
- **Only the user enables.** The page shows the exact text. It cannot change afterwards: an
  improvement is a new version, and an old one can be enabled again.
- **What is disabled is gone from the next message on**, also from the conversation so far: in the
  context, a note takes the place of the text that `load_skill` has returned. The journal keeps it, so
  a version that is enabled again shows its text again. `skill_uses` knows which call has loaded which
  version. Only calls that have succeeded count here: one that a crash cut off is repeated, and gives
  the text of the present version. The skills of the server are not touched.
- **Uses are counted** when `load_skill` returns the text. If fewer than 60 % of the latest ten runs
  that used it succeeded (from five on), the page warns. Nothing is disabled by itself.
- **It keeps out of the way**: no request begins once half of the daily tokens are taken, and no
  draft while three wait. The [ledger](0008-daily-tokens.md) checks this for each request in the same
  UPDATE as the daily limit (`Payer.share`), so also inside an answer, for a summary, a grade and a
  retry. Then the work pauses, which is no failure, and goes on when there are tokens again: a run
  of a trial is `PAUSED` like one that waits for an approval, keeps its steps, and is queued again. If
  it gets no further on three days in a row, the trial is given up, so that it does not keep its place
  among the three for good. A day is one of the ledger. It counts if the trial was refused tokens that
  cannot come back on this day, also before its first request, and if nothing new was stored: no tasks,
  no step of an answer, no result. A day in between that does not count starts the row again.
- **The ids of the trial runs** follow from the draft, the task and the side, and from the round if the
  trial has begun again. So a crash repeats nothing that is done.

## What else was possible

- **Ask first, then try.** Saves tokens for drafts nobody wants, but the user would have to judge a
  text without knowing whether it helps.
- **Let the agent write skills during a conversation.** Simpler, but it sees one case only, and
  whatever is in the context, untrusted text too, would get into the skill.
- **Group by the meaning of the requests.** Finds more than the same set of tools does, but needs embeddings and a
  threshold that nobody has data for yet. The model that drafts decides whether the runs belong
  together.
- **Turn the steps into a program or a graph.** Cheaper to run, but it breaks with every request that is a
  little different. A skill still leaves the decision to the model.

## What it costs

- Up to six runs of at most 80,000 tokens for each draft, and eight short calls.
- Three tasks that run once are a hint, not a proof. The same model writes the tasks, answers and
  grades.
- Most plugins (agenda, mail, study, web pages) and the document search return untrusted content. So
  work with them gives no material.
- The last request that begins below a half may end above it.
- With few daily tokens a trial can take many days: each answer may take 80,000. It keeps one of the
  three places until then.
- Text of a disabled skill can live on in the model's own words, in an answer or a summary. A note in
  the rules says that it does not apply any more. A run that is in progress keeps the skill until it
  ends, or until it is taken up again after an approval or a crash.
- The check of the tool names only reads words. A text can describe a tool without naming it. The
  permissions decide what may be called, whatever a skill says.
- "Succeeded" means that the run has ended with an answer, not that the user liked it.
