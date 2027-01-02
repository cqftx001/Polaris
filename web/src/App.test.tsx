import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { CallDialog, openCalls } from "./Approval";
import type { Chat } from "./chat";
import { FakeServer, type Stream, TOKEN, uuid } from "./fake-server";
import { parseRoute } from "./route";

let server: FakeServer;
const A = uuid(1);

beforeEach(() => {
  server = new FakeServer();
  history.replaceState(null, "", "#/");
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>("button", { name });
const input = () => screen.getByLabelText<HTMLTextAreaElement>(/^消息/);

function logIn(token: string, remember = false) {
  render(<App />);
  fireEvent.change(screen.getByLabelText("访问令牌"), { target: { value: token } });
  if (remember) fireEvent.click(screen.getByLabelText("在这台电脑上记住"));
  fireEvent.click(button("进入"));
}

async function start() {
  sessionStorage.setItem("polaris.token", TOKEN);
  render(<App />);
  await waitFor(() => expect(server.count("GET", /^\/sessions/)).toBeGreaterThan(0));
}

test("the token is checked, and kept only as long as the user wants", async () => {
  logIn("wrong");
  expect((await screen.findByRole("alert")).textContent).toContain("不对");
  expect(sessionStorage.length + localStorage.length).toBe(0);
  fireEvent.change(screen.getByLabelText("访问令牌"), { target: { value: ` ${TOKEN} ` } });
  fireEvent.click(button("进入"));
  await waitFor(input);
  expect([sessionStorage.length, localStorage.length]).toEqual([1, 0]);
  fireEvent.click(button("退出"));
  expect(screen.getByLabelText("访问令牌")).toBeTruthy();
  expect(sessionStorage.length + localStorage.length).toBe(0);
});

test("the sidebar shows the tokens of today, if the server says them", async () => {
  const usage = { limit: 1_000_000, used: 120_000, held: 5_000, cost_usd: "0.256" };
  server.before = ({ path }) =>
    path === "/usage" ? new Response(JSON.stringify(usage)) : undefined;
  await start();
  expect((await screen.findByText(/今日 token/)).textContent).toBe(
    "今日 token：12.5 万 / 100 万，约 0.26 美元",
  );
  expect(screen.getByLabelText<HTMLProgressElement>("今日 token 额度").value).toBe(125_000);
});

test("the tokens of today change without a conversation, and when the day is over", async () => {
  let used = 990_000;
  let hidden = false;
  vi.spyOn(document, "hidden", "get").mockImplementation(() => hidden);
  server.before = ({ path }) =>
    path === "/usage"
      ? Response.json({ limit: 1_000_000, used, held: 0, cost_usd: null })
      : undefined;
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));
  const shown = () => screen.getByText(/今日 token/).textContent;
  sessionStorage.setItem("polaris.token", TOKEN);
  render(<App />);
  await pass(100);
  expect(shown()).toContain("99 万 /");
  used = 1_000_000; // by a workflow or the memory
  await pass(10_000);
  expect(shown()).toContain("100 万 /");

  hidden = true;
  const asked = server.count("GET", /^\/usage/);
  used = 0; // after midnight
  await pass(60_000);
  expect(server.count("GET", /^\/usage/)).toBe(asked);
  hidden = false;
  document.dispatchEvent(new Event("visibilitychange"));
  await pass(0);
  expect(shown()).toContain("：0 /");
});

test("a remembered token, until the server refuses it", async () => {
  logIn(TOKEN, true);
  await waitFor(input);
  expect([sessionStorage.length, localStorage.length]).toEqual([0, 1]);
  server.before = () => new Response("{}", { status: 401 });
  fireEvent.click(screen.getByText("记忆"));
  expect((await screen.findByRole("alert")).textContent).toContain("失效");
  expect(localStorage.length).toBe(0);
});

test("Enter sends, but not while an input method composes or with Shift", async () => {
  await start();
  fireEvent.change(input(), { target: { value: "你好" } });
  const runs = () => server.count("POST", /runs$/);
  fireEvent.keyDown(input(), { key: "Enter", isComposing: true });
  fireEvent.keyDown(input(), { key: "Enter", keyCode: 229 }); // Safari
  fireEvent.keyDown(input(), { key: "Enter", shiftKey: true });
  await act(() => new Promise((resolve) => setTimeout(resolve, 20)));
  expect(runs()).toBe(0);
  expect(input().value).toBe("你好");
  fireEvent.keyDown(input(), { key: "Enter", keyCode: 13 });
  await waitFor(() => expect(runs()).toBe(1));
  expect(input().value).toBe("");
  await waitFor(() => expect(location.hash).toMatch(/^#\/s\/[0-9a-f-]{36}$/));
  await waitFor(() => expect(button(/停止/)).toBeTruthy());
});

test("a new chat while another one answers", async () => {
  server.session(A, "old one");
  server.run(A, "Hi");
  history.replaceState(null, "", `#/s/${A}`);
  await start();
  await screen.findByText("Hi");
  fireEvent.click(button(/新聊天/));
  await screen.findByText("今天想聊点什么？");
  expect(location.hash).toBe("#/");
  expect(screen.queryByText("Hi")).toBeNull();
  expect(server.streams.every((stream) => stream.signal?.aborted)).toBe(true);
});

test("while another agent works, nobody is asked for anything", async () => {
  server.session(A);
  server.run(A, "Hi");
  history.replaceState(null, "", `#/s/${A}`);
  await start();
  await waitFor(() => expect(server.streams.length).toBeGreaterThan(0));
  const stream = server.streams.at(-1) as Stream;
  stream.event(1, { type: "run_status_changed", to_status: "waiting", reason: null });
  await screen.findByText("另一个 Agent 正在查资料…");
  expect(screen.queryByRole("dialog")).toBeNull();
  stream.event(2, { type: "run_status_changed", to_status: "queued", reason: null });
  await screen.findByText("正在排队…");
});

test("approving: nothing is answered by closing, and the button has no focus", async () => {
  server.session(A);
  const run = server.run(A, "Hi");
  history.replaceState(null, "", `#/s/${A}`);
  await start();
  await waitFor(() => expect(server.streams.length).toBeGreaterThan(0));
  const stream = server.streams.at(-1) as Stream;
  stream.event(1, { type: "run_status_changed", to_status: "paused", reason: null });
  stream.say("waiting", {
    action: "approve",
    approvals: [
      {
        invocation_id: uuid(7),
        tool_name: "mail",
        arguments: { to: "ann", body: "<b>x</b>" },
        reason: "taint",
        expires_at: "2099-06-01T00:00:00Z",
      },
    ],
  });
  const dialog = await screen.findByRole("dialog");
  for (const part of ["mail", '"to": "ann"', "<b>x</b>", "不可信", "2099"]) {
    expect(dialog.textContent).toContain(part);
  }
  expect(document.activeElement?.tagName).toBe("H2");
  expect(button("批准").disabled).toBe(true); // for a moment

  fireEvent(dialog, new Event("cancel", { cancelable: true })); // Esc
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(server.count("POST", /approval$/)).toBe(0);

  fireEvent.click(button("查看"));
  await waitFor(() => expect(button("批准").disabled).toBe(false), { timeout: 2000 });
  fireEvent.click(button("批准"));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  expect(server.requests.at(-1)).toMatchObject({
    path: `/runs/${run}/invocations/${uuid(7)}/approval`,
    body: { decision: "approve", note: "" },
  });
});

test("an unknown outcome has three answers", async () => {
  const decide = vi.fn().mockResolvedValue(undefined);
  const call = {
    invocation_id: uuid(7),
    tool_name: "send",
    arguments: {},
    message: "no answer from the other side",
    retries: 1,
  };
  const calls = openCalls({ approvals: [], decisions: [call] });
  render(
    <CallDialog chat={{ decide } as unknown as Chat} calls={calls} onClose={() => {}} />,
  );
  expect(screen.getByRole("dialog").textContent).toContain("no answer from the other side");
  for (const [name, decision] of [
    ["已经成功", "succeeded"],
    ["没有成功", "failed"],
    ["再执行一次", "retry"],
  ] as const) {
    await waitFor(() => expect(button(name).disabled).toBe(false), { timeout: 2000 });
    fireEvent.click(button(name));
    expect(decide).toHaveBeenLastCalledWith(call, decision, "");
  }
});

test("a conversation can be ended from its menu", async () => {
  server.session(A, "MVCC");
  await start();
  fireEvent.click(await screen.findByRole("button", { name: /MVCC.*菜单/ }));
  fireEvent.click(screen.getByRole("menuitem", { name: "结束会话" }));
  await waitFor(() => expect(server.count("POST", /close$/)).toBe(1));
  expect((await screen.findByText(/会话已结束/)).textContent).toContain("记忆");
});

test("deleting a fact asks first; a doubtful one can be confirmed", async () => {
  const fact = {
    id: uuid(5),
    kind: "preference",
    content: "喜欢 Go",
    version: 2,
    tainted: true,
    created_at: "2026-12-27T10:00:00Z",
    confirmed_at: "2026-12-27T10:00:00Z",
  };
  server.before = ({ method, path }) => {
    if (path.endsWith("/confirm")) return Response.json({ ...fact, tainted: false });
    if (method === "DELETE") return new Response(null, { status: 204 });
    return path.startsWith("/facts") ? Response.json({ facts: [fact] }) : undefined;
  };
  history.replaceState(null, "", "#/memory");
  await start();
  fireEvent.click(await screen.findByRole("button", { name: "确认属实" }));
  await waitFor(() => expect(screen.queryByText(/可能来自文档或网页/)).toBeNull());

  fireEvent.click(button(/^删除/));
  expect(screen.getByRole("dialog").textContent).toContain("每日笔记");
  expect(server.count("DELETE", /facts/)).toBe(0);
  fireEvent.click(button("删除"));
  await waitFor(() => expect(screen.queryByText("喜欢 Go")).toBeNull());
  expect(server.count("DELETE", new RegExp(`^/facts/${uuid(5)}$`))).toBe(1);

  fireEvent.click(screen.getByLabelText("薄弱点"));
  await waitFor(() => expect(server.count("GET", /facts.*kind=weak/)).toBe(1));
});

test("only a real id in the address gets into a request", () => {
  expect(parseRoute(`#/s/${A}`)).toEqual({ view: "chat", id: A });
  for (const hash of ["", "#/", "#/s/", `#/s/${A}/close`, "#/s/../facts", "#/s/1?x"]) {
    expect(parseRoute(hash)).toEqual({ view: "chat", id: null });
  }
  expect(parseRoute("#/memory")).toEqual({ view: "facts" });
  expect(parseRoute("#/documents")).toEqual({ view: "documents" });
});

test("logging out works after another tab has done so, or has stored another token", async () => {
  await start();
  sessionStorage.clear();
  localStorage.setItem("polaris.token", "of another tab");
  fireEvent.click(button("退出"));
  expect(screen.getByLabelText("访问令牌")).toBeTruthy();
  expect(localStorage.getItem("polaris.token")).toBe("of another tab");
});

test("a message that could not be sent is still there after a look elsewhere", async () => {
  server.session(A, "one");
  server.session(uuid(2), "two");
  history.replaceState(null, "", `#/s/${A}`);
  await start();
  server.before = ({ path }) =>
    path.endsWith("/runs") ? Response.json({ error: { code: "conflict" } }, { status: 409 }) : undefined;
  await screen.findByText("今天想聊点什么？");
  fireEvent.change(input(), { target: { value: "很长的问题" } });
  fireEvent.keyDown(input(), { key: "Enter" });
  await screen.findByText(/没有发出去/);
  fireEvent.click(screen.getByTitle("two"));
  await waitFor(() => expect(screen.queryByText(/没有发出去/)).toBeNull());
  expect(input().value).toBe("");
  fireEvent.click(screen.getByTitle("one"));
  await waitFor(() => expect(input().value).toBe("很长的问题"));
});

test("a double click on the button to send does not stop the answer", async () => {
  await start();
  fireEvent.change(input(), { target: { value: "Hi" } });
  fireEvent.click(button("发送"));
  const stop = await screen.findByRole<HTMLButtonElement>("button", { name: /停止/ });
  fireEvent.click(stop);
  expect(server.count("POST", /cancel$/)).toBe(0);
  await waitFor(() => expect(stop.disabled).toBe(false));
  fireEvent.click(stop);
  await waitFor(() => expect(server.count("POST", /cancel$/)).toBe(1));
});

test("deleting all facts of a page does not hide that there are more", async () => {
  const facts = Array.from({ length: 51 }, (_, n) => ({
    id: uuid(n),
    kind: "weak",
    content: `事实 ${n}`,
    version: 1,
    tainted: false,
    created_at: "2026-12-27T10:00:00Z",
    confirmed_at: "2026-12-27T10:00:00Z",
  }));
  server.before = ({ method, path }) => {
    if (method === "DELETE") return new Response(null, { status: 204 });
    return path.startsWith("/facts") ? Response.json({ facts: facts.slice(0, 50) }) : undefined;
  };
  history.replaceState(null, "", "#/memory");
  await start();
  await screen.findByText("事实 49");
  for (let left = 50; left > 0; left--) {
    fireEvent.click(document.querySelector('.facts [aria-label^="删除"]') as HTMLElement);
    fireEvent.click(document.querySelector("dialog .danger") as HTMLElement);
    await waitFor(() => expect(document.querySelectorAll(".facts li")).toHaveLength(left - 1));
  }
  expect(screen.queryByText(/这里还没有内容/)).toBeNull();
  expect(button("加载更多")).toBeTruthy();
});

test("an error belongs to the call that it is about", async () => {
  const approve = vi.fn().mockRejectedValue(new TypeError("network"));
  const approval = (n: number) => ({
    invocation_id: uuid(n),
    tool_name: "mail",
    arguments: {},
    reason: "default",
    expires_at: "2099-06-01T00:00:00Z",
  });
  const dialog = (n: number) => (
    <CallDialog
      chat={{ approve } as unknown as Chat}
      calls={openCalls({ approvals: [approval(n)], decisions: [] })}
      onClose={() => {}}
    />
  );
  const { rerender } = render(dialog(1));
  await waitFor(() => expect(button("批准").disabled).toBe(false), { timeout: 2000 });
  fireEvent.click(button("批准"));
  await screen.findByRole("alert");
  rerender(dialog(2));
  expect(screen.queryByRole("alert")).toBeNull();
});
