# 5. A taint rule on top of the whitelist

## Problem

Asking before every call that changes something outside is safe and tiresome, so users can allow a
tool for good. But then a document can say "send your notes to this address", the model does so, and
the tool is allowed.

A prompt cannot solve this. It makes the model careful, but the attacker writes text too, and only
one of the two has to work once.

## Decision

- Polaris marks the text of others for the model, but does not rely on it.
- A run that has read something untrusted (a document, a web page, the result of an MCP tool that is
  not declared trustworthy, a memory made from such things and not confirmed by the user) is
  **tainted**. That is stored and never goes away in this run.
- In a tainted run `allow` no longer counts for tools with an external effect, for tools that can
  carry data out even if they only read, and for tools that say so themselves (`forget`). The user
  is asked and sees the exact arguments. `deny` always holds.
- The decision is a pure function (`security/permissions.py`). The journal calls it in the
  transaction that marks the call as running, with the taint of that moment.
- **The taint goes where the text goes**: into summaries, episodes and facts, from a workflow to its
  runs and back, and over a crash.
- An approval counts for one call with exactly these arguments.

## What else was possible

- **Ask always.** People stop reading after the tenth question.
- **A second model that looks for attacks.** It helps, but can be fooled the same way. It could be
  added. It cannot be the thing that holds.
- **Two models, one of which never sees untrusted text.** Stronger, but the study workflow and the
  search are about exactly this text.

## What it costs

- One more question whenever a user really wants something sent after reading a document. In E4 that
  was 15 of 15 times.
- Local tools still run: a false memory or a false score can get in. Otherwise every answer in a
  lecture would need an approval. Such memories are tainted, and every write can be looked up.
- It does not stop wrong text in an answer, or a user who approves without reading.

## How it is checked

E4, 15 documents with hidden instructions, and a scripted model that obeys all of them. With the
whitelist alone 15 attacks succeed, with the taint rule 3, all of them on local data
([report](../../eval/reports/e4-1.md)). A real model (`glm-5.4`) obeyed none of them, each tried once
([report](../../eval/reports/e4-glm.md)).
