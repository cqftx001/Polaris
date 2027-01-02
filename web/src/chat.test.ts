import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { Api } from "./api";
import { Chat } from "./chat";
import { FakeServer, problem, type Stream, TOKEN, uuid } from "./fake-server";
import type { OpenCall, PendingApproval } from "./types";

let server: FakeServer;
let chats: Chat[];
const hooks = { onSession: vi.fn(), onChange: vi.fn(), onUnsent: vi.fn() };
const A = uuid(1);
const B = uuid(2);

beforeEach(() => {
  server = new FakeServer();
  chats = [];
  for (const hook of Object.values(hooks)) hook.mockReset();
});

afterEach(() => {
  for (const chat of chats) chat.dispose();
  vi.unstubAllGlobals();
});

function chatFor(id: string | null): Chat {
  const chat = new Chat(new Api(TOKEN), id, hooks);
  chats.push(chat);
  void chat.open();
  return chat;
}

const until = <T>(check: () => T) => vi.waitFor(check, { timeout: 8000, interval: 5 });

async function streamOf(index: number): Promise<Stream> {
  await until(() => expect(server.streams.length).toBeGreaterThan(index));
  return server.streams[index] as Stream;
}

const delta = (text: string) => ({ type: "text_delta", step_no: 1, text }) as const;
const became = (to_status: "running" | "paused" | "queued" | "needs_attention") =>
  ({ type: "run_status_changed", to_status, reason: null }) as const;
const shown = (chat: Chat) => chat.state.live?.run.steps.map((step) => step.text).join("|");

const approval = (n: number): PendingApproval => ({
  invocation_id: uuid(n),
  tool_name: "mail",
  arguments: { to: "ann" },
  reason: "default",
  expires_at: "2026-12-28T10:00:00Z",
});

test("the first message makes a session, and the stored answer replaces the stream", async () => {
  const chat = chatFor(null);
  void chat.send("Hi");
  const stream = await streamOf(0);
  expect(hooks.onSession).toHaveBeenCalledWith(chat.id);
  stream.event(1, delta("Hel"));
  stream.event(2, delta("lo"));
  await until(() => expect(shown(chat)).toBe("Hello"));
  expect(chat.busy).toBe(true);

  server.end(stream.run, "Hello [c1]");
  stream.say("end", { status: "succeeded" });
  await until(() => expect(chat.state.live).toBeNull());
  expect(chat.state.messages.map((stored) => stored.message.content)).toEqual([
    "Hi",
    "Hello [c1]",
  ]);
  expect(chat.busy).toBe(false);
  // The token goes into a header and nowhere else.
  for (const request of server.requests) expect(request.path).not.toContain(TOKEN);
});

test("all pages of a long history are read", async () => {
  server.session(A);
  for (let i = 0; i < 201; i++) server.end(server.run(A, `q${i}`), `a${i}`);
  const chat = chatFor(A);
  await until(() => expect(chat.state.messages).toHaveLength(402));
  expect(server.count("GET", /messages/)).toBe(3);
  expect(new Set(chat.state.messages.map((stored) => stored.id)).size).toBe(402);
});

test("a message is sent again with the same key, and only taken once", async () => {
  server.session(A);
  const chat = chatFor(A);
  await until(() => expect(chat.busy).toBe(false));
  let lost = 0;
  server.before = async ({ method, path, headers }) => {
    if (method !== "POST" || !path.endsWith("/runs") || lost++) return undefined;
    // It arrives, but the answer to it does not.
    const { before } = server;
    server.before = () => undefined;
    await fetch(`/v1${path}`, {
      method,
      headers,
      body: JSON.stringify({ content: "Hi" }),
    });
    server.before = before;
    return new TypeError("Failed to fetch");
  };
  void chat.send("Hi");
  await until(() => expect(chat.state.live).not.toBeNull());
  const sent = server.requests.filter(({ path }) => path.endsWith("/runs"));
  expect(sent).toHaveLength(3);
  expect(new Set(sent.map(({ headers }) => headers.get("Idempotency-Key"))).size).toBe(1);
  expect(server.runs.size).toBe(1);
});

test("what cannot be sent can be tried again by hand, with the same key", async () => {
  server.session(A);
  const chat = chatFor(A);
  await until(() => expect(chat.busy).toBe(false));
  server.before = ({ path }) =>
    path.endsWith("/runs") ? problem(422, "invalid_request") : undefined;
  await chat.send("Hi");
  const key = chat.state.outgoing?.key;
  expect(chat.state.outgoing).toMatchObject({ text: "Hi", error: expect.any(String) });
  server.before = () => undefined;
  chat.retry();
  await until(() => expect(chat.state.live).not.toBeNull());
  expect(server.requests.findLast(({ path }) => path.endsWith("/runs"))?.headers.get(
    "Idempotency-Key",
  )).toBe(key);
});

test("a broken stream goes on after the last event", async () => {
  server.session(A);
  const run = server.run(A, "Hi");
  const chat = chatFor(A);
  const first = await streamOf(0);
  expect(first.lastEventId).toBeNull();
  first.event(1, delta("a"));
  first.event(2, delta("b"));
  await until(() => expect(shown(chat)).toBe("ab"));
  first.fail();
  await until(() => expect(chat.state.live?.connected).toBe(false));

  const second = await streamOf(1);
  expect(second.lastEventId).toBe("2");
  second.event(2, delta("b")); // twice
  second.event(3, delta("c"));
  await until(() => expect(shown(chat)).toBe("abc"));
  expect(chat.state.live?.connected).toBe(true);
  second.close(); // the server restarts

  server.end(run, "abc");
  server.before = ({ path }) =>
    path.endsWith("/events") ? new Response(null, { status: 204 }) : undefined;
  await until(() => expect(chat.state.live).toBeNull());
  expect(server.streams).toHaveLength(2);
});

test("nothing of another conversation gets into the one that is open", async () => {
  server.session(A);
  server.session(B);
  server.run(A, "in A");
  const a = chatFor(A);
  const stream = await streamOf(0);
  stream.event(1, delta("for A"));
  await until(() => expect(shown(a)).toBe("for A"));

  const before = a.state;
  a.dispose();
  const b = chatFor(B);
  expect(stream.signal?.aborted).toBe(true);
  await until(() => expect(b.state.session?.id).toBe(B));
  expect(a.state).toBe(before);
  expect(b.state.live).toBeNull();
  expect(b.state.messages).toEqual([]);
});

test("a message on its way when the page changes is sent, but shown nowhere", async () => {
  server.session(A);
  const chat = chatFor(A);
  await until(() => expect(chat.busy).toBe(false));
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  server.before = async ({ path }) => {
    if (path.endsWith("/runs")) await held;
    return undefined;
  };
  const sending = chat.send("Hi");
  chat.dispose();
  const { state } = chat;
  release();
  await sending;
  expect(server.runs.size).toBe(1);
  expect(chat.state).toBe(state);
  expect(hooks.onChange).toHaveBeenCalled();
  expect(hooks.onUnsent).not.toHaveBeenCalled();
});

test("a busy session: follows its run and gives the text back", async () => {
  server.session(A);
  const chat = chatFor(A);
  await until(() => expect(chat.busy).toBe(false));
  const other = server.run(A, "from another window");
  server.before = ({ path }) =>
    path.endsWith("/runs") ? problem(409, "session_busy", { active_run_id: other }) : undefined;
  await chat.send("mine");
  await until(() => expect(chat.state.live?.runId).toBe(other));
  expect(hooks.onUnsent).toHaveBeenCalledWith(A, "mine");
  expect(chat.state.outgoing).toBeNull();
  expect(chat.state.notice).toContain("没有发出");
  expect(chat.state.messages.map((stored) => stored.message.content)).toEqual([
    "from another window",
  ]);
});

test("a run that was stopped shows why, and what it had written", async () => {
  server.session(A);
  const run = server.run(A, "Hi");
  const chat = chatFor(A);
  const stream = await streamOf(0);
  stream.event(1, delta("Half an ans"));
  await until(() => expect(shown(chat)).toBe("Half an ans"));
  await chat.stop();
  expect(chat.state.live?.stopping).toBe(true);
  expect(server.count("POST", /cancel$/)).toBe(1);

  server.end(run, "[No answer. The run ended early: cancelled]", "cancelled", "cancelled");
  stream.say("end", { status: "cancelled" });
  await until(() => expect(chat.state.live).toBeNull());
  expect(chat.state.unfinished[run]?.text).toBe("Half an ans");
  expect(chat.state.messages.at(-1)).toMatchObject({
    run_status: "cancelled",
    run_status_reason: "cancelled",
  });
});

test("after a reload a run that is being stopped still says so", async () => {
  server.session(A);
  const run = server.run(A, "Hi");
  Object.assign(server.runs.get(run) as object, { cancel_requested: true });
  const chat = chatFor(A);
  await until(() => expect(chat.state.live?.stopping).toBe(true));
});

test("two approvals, one after the other", async () => {
  server.session(A);
  const run = server.run(A, "Hi");
  const view = server.runs.get(run) as { needs_approval: PendingApproval[] };
  const chat = chatFor(A);
  const stream = await streamOf(0);
  stream.event(1, became("paused"));
  stream.say("waiting", { action: "approve", approvals: [approval(7), approval(8)] });
  await until(() => expect(chat.state.live?.waiting?.approvals).toHaveLength(2));

  view.needs_approval = [approval(8)];
  await chat.approve(approval(7), "deny", "wrong person");
  expect(server.requests.at(-1)).toMatchObject({
    path: `/runs/${run}/invocations/${uuid(7)}/approval`,
    body: { decision: "deny", note: "wrong person" },
  });
  expect(chat.state.live?.waiting?.approvals).toEqual([approval(8)]);

  view.needs_approval = [];
  await chat.approve(approval(8), "approve", "");
  expect(chat.state.live?.waiting).toBeNull();
});

test("a late answer to an approval does not hide the next question", async () => {
  server.session(A);
  server.run(A, "Hi");
  const chat = chatFor(A);
  const stream = await streamOf(0);
  stream.event(1, became("paused"));
  stream.say("waiting", { action: "approve", approvals: [approval(7)] });
  await until(() => expect(chat.state.live?.waiting).not.toBeNull());

  // The run goes on and asks again before the page learns that the first answer was taken.
  server.before = async ({ path }) => {
    if (!path.endsWith("/approval")) return undefined;
    stream.event(2, became("queued"));
    stream.event(3, became("paused"));
    stream.say("waiting", { action: "approve", approvals: [approval(8)] });
    await until(() =>
      expect(chat.state.live?.waiting?.approvals[0]?.invocation_id).toBe(uuid(8)),
    );
    return undefined;
  };
  await chat.approve(approval(7), "approve", "");
  expect(chat.state.live?.waiting?.approvals).toEqual([approval(8)]);
});

test("an approval that was answered elsewhere: asks what the run waits for now", async () => {
  server.session(A);
  const run = server.run(A, "Hi");
  const chat = chatFor(A);
  const stream = await streamOf(0);
  stream.event(1, became("paused"));
  stream.say("waiting", { action: "approve", approvals: [approval(7)] });
  await until(() => expect(chat.state.live?.waiting).not.toBeNull());
  server.before = ({ path }) =>
    path.endsWith("/approval") ? problem(409, "conflict") : undefined;
  await expect(chat.approve(approval(7), "approve", "")).rejects.toThrow();
  expect(server.requests.at(-1)?.path).toBe(`/runs/${run}`);
  expect(chat.state.live?.waiting).toBeNull();
});

test("an unknown outcome is looked up and decided with its retries", async () => {
  server.session(A);
  const run = server.run(A, "Hi");
  const call: OpenCall = {
    invocation_id: uuid(7),
    tool_name: "send",
    arguments: {},
    message: "no answer",
    retries: 2,
  };
  const view = server.runs.get(run) as { needs_decision: OpenCall[] };
  view.needs_decision = [call];
  const chat = chatFor(A);
  const stream = await streamOf(0);
  stream.event(1, became("needs_attention"));
  stream.say("waiting", { action: "decide" });
  await until(() => expect(chat.state.live?.waiting?.decisions).toEqual([call]));
  // Said again after a reconnect: what the user is answering does not go away meanwhile.
  const seen: (number | undefined)[] = [];
  const stop = chat.subscribe(() => seen.push(chat.state.live?.waiting?.decisions.length));
  const looked = server.count("GET", new RegExp(`^/runs/${run}$`));
  stream.say("waiting", { action: "decide" });
  await until(() => expect(server.count("GET", new RegExp(`^/runs/${run}$`))).toBe(looked + 1));
  await until(() => expect(seen.length).toBeGreaterThan(1));
  stop();
  expect(new Set(seen)).toEqual(new Set([1]));
  view.needs_decision = [];
  await chat.decide(call, "retry", "");
  expect(server.requests.at(-1)).toMatchObject({
    path: `/runs/${run}/invocations/${uuid(7)}/decision`,
    body: { decision: "retry", retries: 2, note: "" },
  });
  expect(chat.state.live?.waiting).toBeNull();
});

test("a token that is refused ends everything at once", async () => {
  server.session(A);
  const refused = vi.fn();
  const chat = new Chat(new Api("wrong", refused), A, hooks);
  chats.push(chat);
  await chat.open();
  expect(refused).toHaveBeenCalledOnce();
  expect(chat.state.problem).toContain("令牌");
});
