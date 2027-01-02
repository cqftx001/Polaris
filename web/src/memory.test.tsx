import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { FakeServer, problem, TOKEN, uuid } from "./fake-server";
import type { Fact } from "./types";

let server: FakeServer;
let facts: Fact[];
let refuse: Response | null;

function fact(n: number, change: Partial<Fact> = {}): Fact {
  return {
    id: uuid(n),
    kind: "preference",
    content: `事实 ${n}`,
    version: 1,
    tainted: false,
    created_at: "2026-12-30T10:00:00Z",
    confirmed_at: "2026-12-30T10:00:00Z",
    pinned_at: null,
    ...change,
  };
}

const change = (id: string, by: Partial<Fact>) => {
  facts = facts.map((old) => (old.id === id ? { ...old, ...by } : old));
  return Response.json(facts.find((one) => one.id === id || one.id === by.id));
};

beforeEach(() => {
  facts = [];
  refuse = null;
  server = new FakeServer();
  server.before = ({ method, path, body }) => {
    if (!path.startsWith("/facts")) return undefined;
    if (method === "GET") {
      const pinned = path.includes("pinned=true");
      return Response.json({ facts: facts.filter((one) => !pinned || one.pinned_at) });
    }
    if (refuse) {
      const answer = refuse;
      refuse = null;
      return answer;
    }
    const id = path.split("/")[2] ?? "";
    if (path.endsWith("/pin")) {
      const pinned_at = method === "PUT" ? "2026-12-31T10:00:00Z" : null;
      return change(id, { pinned_at, tainted: false });
    }
    if (method === "PATCH") return change(id, { ...body, id: uuid(90), version: 2 });
    const made = fact(80, body);
    facts = [made, ...facts];
    return Response.json(made, { status: 201 });
  };
  sessionStorage.setItem("polaris.token", TOKEN);
  history.replaceState(null, "", "#/memory");
});

afterEach(() => {
  sessionStorage.clear();
  vi.unstubAllGlobals();
});

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const dialog = () => within(screen.getByRole("dialog"));

test("a fact is pinned and unpinned", async () => {
  facts = [fact(1, { tainted: true }), fact(2)];
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "置顶：事实 1" }));
  await screen.findByRole("button", { name: "取消置顶：事实 1" });
  expect(screen.queryByText(/可能来自文档或网页/)).toBeNull();

  fireEvent.click(screen.getByLabelText("置顶", { selector: "input" }));
  await waitFor(() => expect(screen.queryByText("事实 2")).toBeNull());
  fireEvent.click(await screen.findByRole("button", { name: "取消置顶：事实 1" }));
  await waitFor(() => expect(screen.queryByText("事实 1")).toBeNull());
  expect(server.count("PUT", /pin$/)).toBe(1);
  expect(server.count("DELETE", new RegExp(`^/facts/${uuid(1)}/pin$`))).toBe(1);
});

test("too much is pinned", async () => {
  facts = [fact(1)];
  refuse = problem(409, "too_much_pinned");
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "置顶：事实 1" }));
  await screen.findByText(/置顶的内容太多了/);
  expect(button("置顶：事实 1")).toBeTruthy();
});

test("a fact is edited", async () => {
  facts = [fact(1)];
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "编辑：事实 1" }));
  const text = dialog().getByLabelText(/内容/) as HTMLTextAreaElement;
  expect(text.value).toBe("事实 1");
  fireEvent.change(text, { target: { value: "  " } });
  expect((button("保存") as HTMLButtonElement).disabled).toBe(true);
  fireEvent.change(text, { target: { value: "喜欢 Go" } });
  fireEvent.change(dialog().getByLabelText("类型"), { target: { value: "profile" } });
  fireEvent.click(button("保存"));
  await screen.findByRole("button", { name: "编辑：喜欢 Go" });
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(screen.getByText(/第 2 版/)).toBeTruthy();
  const sent = server.requests.find((request) => request.method === "PATCH");
  expect(sent?.path).toBe(`/facts/${uuid(1)}`);
  expect(sent?.body).toEqual({ content: "喜欢 Go", kind: "profile" });
});

test("a fact that has changed meanwhile is only replaced after another click", async () => {
  facts = [fact(1)];
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "编辑：事实 1" }));
  fireEvent.change(dialog().getByLabelText(/内容/), { target: { value: "我写的" } });
  facts = [fact(3, { content: "从对话学到的" })];
  refuse = problem(409, "fact_changed", { current: facts[0] });
  fireEvent.click(button("保存"));
  expect((await dialog().findByRole("alert")).textContent).toContain("从对话学到的");
  expect((dialog().getByLabelText(/内容/) as HTMLTextAreaElement).value).toBe("我写的");
  fireEvent.click(button("保存"));
  await screen.findByRole("button", { name: "置顶：我写的" });
  expect(server.count("PATCH", new RegExp(uuid(3)))).toBe(1);

  // A button in the list shows what holds now instead.
  facts = [fact(5, { content: "又变了" })];
  refuse = problem(409, "fact_changed", { current: facts[0] });
  fireEvent.click(button("置顶：我写的"));
  await screen.findByText("又变了");
  expect(screen.queryByText("我写的")).toBeNull();
});

test("a fact is added", async () => {
  render(<App />);
  await screen.findByText(/这里还没有内容/);
  fireEvent.click(button("添加一条"));
  fireEvent.change(dialog().getByLabelText(/内容/), { target: { value: "住在洛杉矶" } });
  fireEvent.change(dialog().getByLabelText("类型"), { target: { value: "profile" } });
  refuse = problem(503, "database_unavailable");
  fireEvent.click(button("保存"));
  await dialog().findByRole("alert"); // what was written stays
  fireEvent.click(button("保存"));
  await screen.findByRole("button", { name: "编辑：住在洛杉矶" });
  expect(server.requests.at(-2)?.body).toEqual({ content: "住在洛杉矶", kind: "profile" });
});
