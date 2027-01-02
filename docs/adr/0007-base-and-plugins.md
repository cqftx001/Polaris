# 7. What belongs in the base, and what in a plugin

## Problem

Polaris started as a learning agent. If every new ability went into the same code, it would become
an application that nobody can use for anything else. If everything were a plugin, a plugin could go
around the permissions.

## Decision

From top to bottom, the first that fits:

| If it ... | it is | for example |
|---|---|---|
| is needed by all abilities, or must not be avoidable | in the base | permissions, journal, memory, search in documents |
| is only instructions or a template for the model | a **skill** | how to explain an interview question |
| waits for the user in the middle, or needs the agent, the memory or approvals again and again | a workflow in a **pack** | studying a lecture |
| has its own data, code or fixed process, with clear input and output | an **MCP server** | the study server, the agenda and mail |

- The code of the base names no pack. `config/workflows.toml` says which ones to load, and a test
  checks that there is no other import.
- One ability can have several parts. For learning the study server keeps the scores, a skill has
  the templates, and the pack has the lecture workflow.
- **A pack runs inside the process and has all its rights**, so only our own code can be one. What
  others wrote comes in as an MCP server, a process of its own.
- **An MCP server does not decide how its tools are treated.** The configuration says that. It is
  still a program with the rights of the user who starts it. The descriptions of its tools are kept
  in `mcp_tools.lock` and read by a person. If a server changes one later, the tool is switched off,
  because a description is text that the model reads as instructions.
- An agent project that was built on its own can become an MCP server later: its core stays where it
  is and gets one more entrance. The base then only changes in its configuration.

## What else was possible

- **Workflows as MCP servers too.** They would need the runs, approvals and memory of the base from
  the outside, so all of these would have to become a public interface.
- **Python plugins for everything**, found by entry points. Simple, but then anything that is
  installed has all rights.

## What it costs

- Two places to look for one ability.
- An MCP server is a process that has to be started and watched, and can be away. Its tools then
  answer "not available", and everything else goes on.
