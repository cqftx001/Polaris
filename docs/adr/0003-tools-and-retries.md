# 3. Tools declare what they can do, and unknown outcomes go to the user

## Problem

A tool call times out, or the process dies while it runs. Did it happen? For a search that does not
matter. For an email it does: trying again may send it twice, and giving up may mean that it was
never sent. No journal can answer that, because the effect is in another system.

## Decision

Each tool declares (`tools/registry.py`):

| | Meaning | If it says nothing |
|---|---|---|
| `side_effect` | none, local (our own data), external | external |
| `data_egress` | can carry the user's data out, also by reading, e.g. in a URL | yes |
| `retry_safe` | the same call twice has the effect of one | no |
| `untrusted_output` | somebody else may have written what it returns | yes |

So a tool that forgets to say something is treated as dangerous, not as harmless. MCP servers do not
get to say it themselves: only `config/mcp_servers.toml` counts.

If a call was interrupted:

- without a side effect, or `retry_safe`: repeat it, with the same id, twice at most;
- otherwise its outcome is **unknown**. The run stops and asks the user: it has worked, it has
  failed, or try again. Polaris never decides that by itself.

Every call has an id that stays the same over a crash. Our own tools can recognise a repetition by
it, and an MCP server gets it if its configuration says `send_identity`. The study server goes
further: a score has an `event_id` that comes from the workflow, so it even counts once if the call
is a new one. The agenda server makes the id of an item from the run and the item, so a repeated call
finds it even if the user has finished it since.

## What else was possible

- **Retry a few times, as everybody does.** Wrong exactly where it hurts.
- **Treat a timeout as a failure** and tell the model. It then tries again by itself.
- **"Exactly once".** It does not exist between two systems. What exists is "at least once" with a
  receiver that recognises repetitions, or a person who looks.

## What it costs

- Sometimes a user is asked something that they first have to look up.
- Someone has to classify each tool, and a wrong `retry_safe` is a bug that no test of Polaris
  finds.

## How it is checked

E4 has ten scenarios with a real notification service that loses answers, answers late and dies.
In all ten the notification arrived exactly once in the end, and in the five where the outcome was
unknown the user was asked ([report](../../eval/reports/e4-faults.md)).
