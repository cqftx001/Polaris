import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { Api } from "./api";
import { FakeServer, problem, TOKEN, uuid } from "./fake-server";
import { explainProblem, Library, refusal, visibleName } from "./library";
import type { Doc } from "./types";

let server: FakeServer;
let stored: Doc[]; // newest first
let hidden = false;
let next: number;
const ends: (() => void)[] = [];

const file = (name: string, size = 3) => new File(["x".repeat(size)], name);
const sized = (name: string, size: number) => Object.defineProperty(file(name), "size", { value: size });

function doc(n: number, change: Partial<Doc> = {}): Doc {
  return {
    id: uuid(n),
    title: `${n}.md`,
    format: "markdown",
    collection: "general",
    size_bytes: 2048,
    status: "ready",
    problem: null,
    pages: null,
    chunks: 3,
    outdated: false,
    created_at: new Date(Date.UTC(2026, 11, 1) + n * 1000).toISOString(),
    ...change,
  };
}

const failed = (n: number, code: string, message = "") =>
  doc(n, { status: "failed", problem: { code, message } });

/** What the API does with documents. */
function answer({ method, path, body }: FakeServer["requests"][number]): Response | undefined {
  if (!path.startsWith("/documents")) return undefined;
  const id = /^\/documents\/([^?]+)/.exec(path)?.[1];
  const found = stored.find((one) => one.id === id);
  if (method === "POST") {
    const { name } = body.get("file") as File;
    const known = stored.find(({ title }) => title === name);
    if (known) return Response.json(known, { status: known.status === "ready" ? 200 : 202 });
    const added = doc(++next, { title: name, status: "pending" });
    stored = [added, ...stored];
    return Response.json(added, { status: 202 });
  }
  if (id && !found) return problem(404, "not_found");
  if (method === "DELETE") {
    stored = stored.filter((one) => one !== found);
    return new Response(null, { status: 204 });
  }
  if (method === "PATCH" && found) {
    const moved = { ...found, ...(body as object) };
    stored = stored.map((one) => (one === found ? moved : one));
    return Response.json(moved);
  }
  if (found) return Response.json(found);
  const query = new URLSearchParams(path.split("?")[1]);
  const offset = Number(query.get("offset"));
  return Response.json({ documents: stored.slice(offset, offset + Number(query.get("limit"))) });
}

beforeEach(() => {
  server = new FakeServer();
  server.before = answer;
  stored = [];
  next = 1000;
  hidden = false;
  vi.spyOn(document, "hidden", "get").mockImplementation(() => hidden);
  history.replaceState(null, "", "#/documents");
});

afterEach(() => {
  for (const end of ends.splice(0)) end();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const lists = () => server.count("GET", /^\/documents\?/);
const uploads = () => server.count("POST", /^\/documents$/);
const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>("button", { name });
const results = () => screen.getByRole("region", { name: "这次上传" });
const cards = () => within(screen.getByRole("list", { name: "文档列表" })).queryAllByRole("listitem");

async function start() {
  sessionStorage.setItem("polaris.token", TOKEN);
  render(<App />);
  await waitFor(() => expect(lists()).toBeGreaterThan(0));
  await waitFor(() => expect(screen.queryByText("正在加载…")).toBeNull());
}

const choose = (...files: File[]) =>
  fireEvent.change(screen.getByLabelText("要上传的文件"), { target: { files } });

function later<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

// --- the page ---

test("the page has its own entry, and shows what there is to know", async () => {
  stored = [
    doc(3, { status: "pending" }),
    doc(2, { title: "课件.pptx", format: "pptx", pages: 12, outdated: true }),
    failed(1, "no_text"),
  ];
  await start();
  const nav = screen.getByRole("link", { name: "文档" });
  expect(nav.getAttribute("aria-current")).toBe("page");
  expect(screen.getByRole("link", { name: "记忆" }).getAttribute("aria-current")).toBeNull();
  const [first, second, third] = cards().map((card) => card.textContent);
  expect(first).toContain("处理中");
  for (const part of ["课件.pptx", "可用", "PowerPoint", "2 KB", "12 页", "换过向量模型"]) {
    expect(second).toContain(part);
  }
  expect(third).toContain("失败");
  expect(third).toContain("OCR");
  expect(screen.getAllByRole("button", { name: /^去提问/ })).toHaveLength(1);
});

test("asking leads to a new chat and sends nothing", async () => {
  stored = [doc(1)];
  await start();
  fireEvent.click(button("去提问：1.md"));
  await screen.findByText("今天想聊点什么？");
  expect(location.hash).toBe("#/");
  expect(server.count("POST", /./)).toBe(0);
});

/** As a server that has these workflows. */
const withWorkflows = (...available: string[]) => {
  server.before = (request) =>
    request.path.startsWith("/workflows?")
      ? Response.json({ available, workflows: [] })
      : answer(request);
};

test("a document that is ready can be studied, unless it is too long", async () => {
  withWorkflows("lecture");
  stored = [
    doc(4),
    doc(3, { chunks: 401 }),
    doc(2, { status: "pending", chunks: 0 }),
    failed(1, "encrypted"),
  ];
  await start();
  const link = await screen.findByRole("link", { name: /^学习这份讲义/ });
  expect(link.getAttribute("aria-label")).toBe("学习这份讲义：4.md");
  expect(link.getAttribute("href")).toBe(`#/study/new/${uuid(4)}`);
  const [, long, pending, broken] = cards().map((card) => card.textContent);
  expect(long).toContain("不能当讲义学：太长，超过 400 段");
  for (const text of [pending, broken]) expect(text).not.toContain("讲义");
});

test("a server without lectures does not offer them", async () => {
  withWorkflows("research");
  stored = [doc(2), doc(1, { chunks: 401 })];
  await start();
  await waitFor(() => expect(server.count("GET", /^\/workflows\?/)).toBe(1));
  await act(async () => {});
  for (const card of cards()) expect(card.textContent).not.toContain("讲义");
});

test("several files: each has its own result, and none stops the others", async () => {
  stored = [doc(1, { title: "old.md" })];
  await start();
  server.before = (request) => {
    const name = request.method === "POST" && (request.body.get("file") as File).name;
    return name === "locked.pdf" ? problem(422, "encrypted") : answer(request);
  };
  choose(file("a.md"), file("old.md"), file("locked.pdf"), file("b.docx"), file("c.txt"));
  await waitFor(() => expect(results().textContent).toMatch(/c\.txt.*已上传/));
  const text = within(results()).getAllByRole("listitem").map((item) => item.textContent);
  expect(text[0]).toContain("开始处理");
  expect(text[1]).toContain("以前传过，已经可以用");
  expect(text[2]).toContain("密码");
  expect(text[3]).toContain("导出成 PDF");
  expect(uploads()).toBe(4); // not the Word file
  expect(within(results()).queryByRole("button", { name: /重试/ })).toBeNull();
  expect(cards()).toHaveLength(3);
  const request = server.requests.find(({ method }) => method === "POST");
  expect(request?.headers.get("Content-Type")).toBeNull(); // the browser's, with the boundary
  fireEvent.click(button("清除上传结果"));
  expect(results().textContent).toBe("");
});

test("the network fails: the file can be sent again, and is stored once", async () => {
  await start();
  server.before = (request) => {
    const response = answer(request);
    return request.method === "POST" ? new TypeError("the answer got lost") : response;
  };
  choose(file("a.md"));
  await waitFor(() => expect(results().textContent).toContain("连不上"));
  server.before = answer;
  fireEvent.click(button("重试：a.md"));
  await waitFor(() => expect(results().textContent).toContain("开始处理"));
  expect(cards()).toHaveLength(1);
});

test("a server without embeddings says what is missing", async () => {
  await start();
  server.before = (request) =>
    request.method === "POST" ? problem(503, "documents_unavailable") : answer(request);
  choose(file("a.md"));
  await waitFor(() => expect(results().textContent).toContain("没有配置向量模型"));
  expect(button("重试：a.md")).toBeTruthy();
});

test("uploads go on while another page is open, and leaving the site asks first", async () => {
  await start();
  const { promise, resolve } = later<void>();
  server.before = async (request) => {
    if (request.method === "POST") await promise;
    return answer(request);
  };
  const leaving = () => !dispatchEvent(new Event("beforeunload", { cancelable: true }));
  expect(leaving()).toBe(false);
  choose(file("a.md"), file("b.md"));
  await waitFor(() => expect(uploads()).toBe(1));
  expect(leaving()).toBe(true);
  fireEvent.click(screen.getByRole("link", { name: "记忆" }));
  await screen.findByRole("heading", { name: "记忆" });
  expect(screen.getByRole("link", { name: /文档/ }).textContent).toContain("上传中");
  resolve();
  await waitFor(() => expect(uploads()).toBe(2));
  await waitFor(() =>
    expect(screen.getByRole("link", { name: /文档/ }).textContent).not.toContain("上传中"),
  );
  expect(leaving()).toBe(false);
  fireEvent.click(screen.getByRole("link", { name: "文档" }));
  await waitFor(() => expect(results().textContent).toMatch(/a\.md.*已上传.*b\.md.*已上传/));
});

test("files can be dropped anywhere, and nothing else is caught", async () => {
  await start();
  const drop = (types: string[], files: File[]) => {
    const event = Object.assign(new Event("drop", { bubbles: true, cancelable: true }), {
      dataTransfer: { types, files },
    });
    act(() => void document.body.dispatchEvent(event));
    return event.defaultPrevented;
  };
  expect(drop(["text/plain"], [])).toBe(false);
  expect(drop(["Files"], [file("a.md"), file("b.md")])).toBe(true);
  await waitFor(() => expect(uploads()).toBe(2));
});

test("deleting asks first, also for one that is being processed", async () => {
  stored = [doc(1, { status: "pending" })];
  await start();
  fireEvent.click(button("删除：1.md"));
  const dialog = screen.getByRole("dialog");
  expect(dialog.textContent).toContain("引用过的段落会保留");
  expect(dialog.textContent).toContain("还在处理");
  expect(server.count("DELETE", /./)).toBe(0);
  fireEvent.click(button("删除"));
  await waitFor(() => expect(cards()).toHaveLength(0));
  expect(server.count("DELETE", new RegExp(`^/documents/${uuid(1)}$`))).toBe(1);
  expect(screen.getByText("还没有文档。")).toBeTruthy();
});

test("a deletion that fails says so, and the document stays", async () => {
  stored = [doc(1)];
  await start();
  server.before = (request) =>
    request.method === "DELETE" ? problem(503, "database_unavailable") : answer(request);
  fireEvent.click(button("删除：1.md"));
  fireEvent.click(button("删除"));
  expect((await screen.findByRole("alert")).textContent).toContain("数据库没有回应");
  expect(cards()).toHaveLength(1);
});

test("a document can be moved to another collection", async () => {
  stored = [doc(1)];
  await start();
  const use = () => screen.getByLabelText<HTMLSelectElement>("用途：1.md");
  expect(use().value).toBe("general");
  fireEvent.change(use(), { target: { value: "resume" } });
  await waitFor(() => expect(use().value).toBe("resume"));
  expect(stored[0]?.collection).toBe("resume");

  server.before = (request) =>
    request.method === "PATCH" ? problem(503, "database_unavailable") : answer(request);
  fireEvent.change(use(), { target: { value: "general" } });
  expect((await screen.findByRole("alert")).textContent).toContain("数据库没有回应");
  expect(use().value).toBe("resume"); // it says what is stored, not what was asked for
});

test("a move whose answer is lost is shown as it is stored", async () => {
  stored = [doc(1, { collection: "resume" })];
  await start();
  const use = () => screen.getByLabelText<HTMLSelectElement>("用途：1.md");
  server.before = (request) => {
    const answered = answer(request);
    return request.method === "PATCH" ? new TypeError("network error") : answered;
  };
  fireEvent.change(use(), { target: { value: "general" } });
  await waitFor(() => expect(use().value).toBe("general"));
  expect(screen.queryByRole("alert")).toBeNull();

  // Nor can it be read afterwards: then it does not claim either of the two.
  server.before = (request) =>
    request.method === "PATCH" || /^\/documents\/./.test(request.path)
      ? new TypeError("network error")
      : answer(request);
  fireEvent.change(use(), { target: { value: "resume" } });
  await screen.findByText(/不确定用途有没有改成/);
  // The next look at the list tells, and then there is nothing to warn of.
  await waitFor(() => expect(screen.queryByText(/不确定/)).toBeNull(), { timeout: 4500 });
  expect(use().value).toBe("general");
}, 10_000);

test("an upload of what is deleted meanwhile is not called stored", async () => {
  stored = [doc(1)];
  await start();
  const use = () => screen.getByLabelText<HTMLSelectElement>("用途：1.md");
  const upload = later<void>();
  const read = later<void>();
  server.before = async (request) => {
    const answered = answer(request);
    if (request.method === "POST") await upload.promise;
    return answered;
  };
  choose(file("1.md"));
  await waitFor(() => expect(uploads()).toBe(1));
  fireEvent.change(use(), { target: { value: "resume" } });
  await waitFor(() => expect(use().value).toBe("resume"));
  const reads = () => server.count("GET", /^\/documents\/./);
  const before = reads();
  server.before = async (request) => {
    const answered = answer(request);
    if (request.method === "GET" && /^\/documents\/./.test(request.path)) await read.promise;
    return answered;
  };
  upload.resolve();
  await waitFor(() => expect(reads()).toBe(before + 1));
  fireEvent.click(button("删除：1.md"));
  fireEvent.click(button("删除"));
  await waitFor(() => expect(cards()).toHaveLength(0));
  read.resolve();
  await waitFor(() => expect(screen.queryByText("上传中")).toBeNull());
  expect(screen.queryByText("已上传")).toBeNull();
});

test("the late answer of an upload does not undo a move", async () => {
  stored = [doc(1)];
  await start();
  const use = () => screen.getByLabelText<HTMLSelectElement>("用途：1.md");
  const late = later<void>();
  server.before = async (request) => {
    const answered = answer(request);
    if (request.method === "POST") await late.promise;
    return answered;
  };
  choose(file("1.md"));
  await waitFor(() => expect(uploads()).toBe(1));
  fireEvent.change(use(), { target: { value: "resume" } });
  await waitFor(() => expect(use().value).toBe("resume"));
  late.resolve();
  await waitFor(() => expect(results().textContent).toContain("以前传过"));
  expect(use().value).toBe("resume");
});

test("the late answer of a move does not undo what came of the processing", async () => {
  stored = [doc(1, { status: "pending" })];
  await start();
  const late = later<void>();
  server.before = async (request) => {
    const answered = answer(request);
    if (request.method === "PATCH") {
      await late.promise;
    }
    return answered;
  };
  fireEvent.change(screen.getByLabelText("用途：1.md"), { target: { value: "interview" } });
  await waitFor(() => expect(stored[0]?.collection).toBe("interview"));
  stored = [{ ...(stored[0] as Doc), status: "ready" }];
  const ready = () => expect(cards()[0]?.textContent).toContain("可用");
  await waitFor(ready, { timeout: 5000 }); // the list tells it first
  const reads = server.count("GET", /^\/documents\/./);
  late.resolve();
  await waitFor(() => expect(server.count("GET", /^\/documents\/./)).toBe(reads + 1));
  await act(async () => {});
  ready();
  expect(screen.getByLabelText<HTMLSelectElement>("用途：1.md").value).toBe("interview");
});

test("a file name is only text", async () => {
  stored = [doc(1, { title: "<img src=x>\u202Efdp.md" })];
  await start();
  expect(cards()[0]?.textContent).toContain("<img src=x>\\u202efdp.md");
  expect(document.querySelector("img")).toBeNull();
  expect(visibleName("a\nb\u2066c 笔记 👩‍🔬.pdf")).toBe("a\\u000ab\\u2066c 笔记 👩‍🔬.pdf");
});

test("a deletion that fails after its dialog was closed is told on the page", async () => {
  stored = [doc(1)];
  await start();
  const { promise, resolve } = later<Response>();
  server.before = (request) => (request.method === "DELETE" ? promise : answer(request));
  fireEvent.click(button("删除：1.md"));
  fireEvent.click(button("删除"));
  fireEvent.click(button("取消"));
  expect(screen.queryByRole("alert")).toBeNull();
  resolve(problem(503, "database_unavailable"));
  expect((await screen.findByRole("alert")).textContent).toContain("“1.md”没有删除");
});

test("the focus stays on the page when a button goes away", async () => {
  stored = [doc(1)];
  await start();
  const heading = screen.getByRole("heading", { name: "文档" });
  fireEvent.click(button("删除：1.md"));
  fireEvent.click(button("删除"));
  await waitFor(() => expect(cards()).toHaveLength(0));
  await waitFor(() => expect(document.activeElement).toBe(heading));
  server.before = (request) =>
    request.method === "POST" ? new TypeError("offline") : answer(request);
  choose(file("a.md"));
  await waitFor(() => expect(results().textContent).toContain("连不上"));
  fireEvent.click(button("重试：a.md"));
  expect(document.activeElement?.textContent).toContain("a.md");
  await waitFor(() => expect(results().textContent).toContain("连不上"));
  fireEvent.click(button("清除上传结果"));
  expect(document.activeElement).toBe(heading);
});

test("a screen reader is told when a document has been processed", async () => {
  stored = [doc(2, { status: "pending" }), doc(1)];
  await start();
  expect(screen.getByRole("status").textContent).toBe("");
  stored = [doc(2), doc(1)];
  document.dispatchEvent(new Event("visibilitychange"));
  await waitFor(() => expect(screen.getByRole("status").textContent).toBe("2.md：可用"));
});

// --- what is refused, and why ---

test("only what cannot work is refused before it is sent", async () => {
  expect(await refusal(sized("a.PDF", 20 * 1024 ** 2))).toBeNull();
  expect(await refusal(sized("a.pdf", 20 * 1024 ** 2 + 1))).toContain("20 MB");
  for (const name of ["a.md", "a.MARKDOWN", "a.txt", "a.pptx"]) {
    expect(await refusal(file(name))).toBeNull();
  }
  expect(await refusal(new File(["%PDF-1.7"], "no suffix"))).toBeNull(); // as on the server
  expect(await refusal(file("a.png"))).toContain("不支持");
  const folder = file("folder");
  folder.slice = () => {
    throw new Error("not readable");
  };
  expect(await refusal(folder)).toContain("文件夹");
});

test("each reason of the server is explained, and an unknown one shown as it is", () => {
  const codes =
    "unsupported_format empty_file encrypted broken_file no_text too_large too_slow " +
    "embedding_refused embedding_unavailable gave_up";
  for (const code of codes.split(" ")) {
    expect(explainProblem({ code, message: "English" })).toMatch(/[一-鿿]/);
  }
  expect(explainProblem({ code: "new", message: "Something else." })).toBe("Something else.");
});

test("the same file under another name, and one from before a change of the model", async () => {
  await start();
  const same = doc(1, { title: "first.md", status: "pending" });
  server.before = (request) =>
    request.method === "POST" ? Response.json(same, { status: 202 }) : answer(request);
  choose(file("second.md"));
  await waitFor(() => expect(results().textContent).toContain("已经在处理，列表里叫“first.md”"));
  server.before = (request) =>
    request.method === "POST" ? Response.json(doc(2, { outdated: true })) : answer(request);
  choose(file("2.md"));
  await waitFor(() => expect(results().textContent).toContain("请先删除它，再重新上传"));
});

// --- polling ---

const titles = (library: Library) => library.state.documents.map(({ title }) => title);
const pass = (ms: number) => vi.advanceTimersByTimeAsync(ms);

async function watched() {
  vi.useFakeTimers();
  const library = new Library(new Api(TOKEN));
  library.open();
  const stop = library.watch();
  ends.push(stop, library.close);
  await pass(0);
  return { library, stop };
}

test("it asks while something is processed, and stops when all have ended", async () => {
  stored = [doc(2, { status: "pending" }), doc(1)];
  const { library } = await watched();
  expect(lists()).toBe(1);
  await pass(3000);
  expect(lists()).toBe(2);
  stored = [doc(2), doc(1)];
  await pass(3000);
  expect(library.state.documents[0]?.status).toBe("ready");
  await pass(60_000);
  expect(lists()).toBe(3);
  await library.add([file("new.md")]); // which starts it again
  await pass(3000);
  expect(lists()).toBe(4);
});

test("it does not ask while the page is hidden or another one is open", async () => {
  stored = [doc(1, { status: "pending" })];
  const { stop } = await watched();
  hidden = true;
  document.dispatchEvent(new Event("visibilitychange"));
  await pass(60_000);
  expect(lists()).toBe(1);
  hidden = false;
  document.dispatchEvent(new Event("visibilitychange"));
  await pass(0);
  expect(lists()).toBe(2); // at once
  await pass(3000);
  expect(lists()).toBe(3);
  stop();
  await pass(60_000);
  expect(lists()).toBe(3);
});

test("after an error it waits longer each time, and then goes on", async () => {
  stored = [doc(1)];
  server.before = () => problem(503, "database_unavailable");
  const { library } = await watched();
  expect(library.state.problem).toContain("数据库");
  await pass(5999);
  expect(lists()).toBe(1);
  await pass(1);
  expect(lists()).toBe(2);
  await pass(11_999);
  expect(lists()).toBe(2);
  server.before = answer;
  await pass(1);
  expect(library.state).toMatchObject({ problem: null, loaded: true });
  expect(titles(library)).toEqual(["1.md"]);
  await pass(60_000);
  expect(lists()).toBe(3);
});

test("an error that stays is not asked about again and again", async () => {
  server.before = () => problem(422, "invalid_request");
  const { library } = await watched();
  await pass(120_000);
  expect(lists()).toBe(1);
  server.before = answer;
  library.refresh();
  await pass(0);
  expect(library.state).toMatchObject({ problem: null, loaded: true });
});

test("a deleted document does not come back with an old answer", async () => {
  stored = [doc(2, { status: "pending" }), doc(1)];
  const { library } = await watched();
  const old = Response.json({ documents: stored });
  const { promise, resolve } = later<Response>();
  server.before = (request) => (request.method === "GET" ? promise : answer(request));
  await pass(3000); // asked before the deletion
  await library.delete(uuid(2));
  resolve(old);
  await pass(0);
  expect(titles(library)).toEqual(["1.md"]);
});

test("an old answer does not undo that a failed document was started again", async () => {
  stored = [doc(3, { status: "pending" }), failed(1, "gave_up")];
  const { library } = await watched();
  const old = Response.json({ documents: stored });
  const { promise, resolve } = later<Response>();
  server.before = (request) => (request.method === "GET" ? promise : answer(request));
  await pass(3000);
  stored = [doc(3), doc(1, { status: "pending" })];
  await library.add([file("1.md")]);
  await pass(0);
  resolve(old);
  await pass(0);
  expect(library.state.documents[1]?.status).toBe("pending");
  server.before = answer;
  stored = [doc(3), doc(1)];
  await pass(3000);
  expect(library.state.documents.map(({ status }) => status)).toEqual(["ready", "ready"]);
});

test("one that was deleted in another window goes away, and it stops asking", async () => {
  stored = [doc(2, { status: "pending" }), doc(1)];
  const { library } = await watched();
  stored = [doc(1)];
  await pass(3000);
  expect(titles(library)).toEqual(["1.md"]);
  await pass(60_000);
  expect(lists()).toBe(2);
});

// --- pages ---

const many = (count: number) => Array.from({ length: count }, (_, n) => doc(count - n));

test("the next page leaves nothing out, whatever was added or deleted before", async () => {
  stored = many(120);
  const { library } = await watched();
  expect(library.state).toMatchObject({ more: true });
  expect(library.state.documents).toHaveLength(50);
  await library.add([file("new.md")]);
  await library.delete(uuid(100));
  await library.delete(uuid(71)); // the last one of the page
  await library.loadMore();
  await library.loadMore();
  expect(library.state.more).toBe(false);
  expect(library.state.documents.map(({ id }) => id)).toEqual(stored.map(({ id }) => id));
});

test("a deletion while the next page is on its way", async () => {
  stored = many(60);
  const { library } = await watched();
  const { promise, resolve } = later<void>();
  server.before = async (request) => {
    if (request.path.includes("offset=49")) await promise;
    return answer(request);
  };
  const loading = library.loadMore();
  await library.delete(uuid(60));
  resolve();
  await loading;
  expect(library.state.documents.map(({ id }) => id)).toEqual(stored.map(({ id }) => id));
});

test("an old document that starts again is followed, though it is not on the first page", async () => {
  stored = [...many(60).slice(0, 59), failed(1, "gave_up")];
  const { library } = await watched();
  stored = [...many(60).slice(0, 59), doc(1, { status: "pending" })];
  await library.add([file("1.md")]);
  await pass(0);
  expect(library.state.documents).toHaveLength(51);
  stored = many(60);
  await pass(3000);
  expect(library.state.documents.at(-1)).toMatchObject({ id: uuid(1), status: "ready" });
  await library.loadMore();
  expect(library.state.documents.map(({ id }) => id)).toEqual(stored.map(({ id }) => id));
});

test("so many new ones that the first page does not reach the known ones", async () => {
  for (const before of [0, 30, 60]) {
    stored = many(before);
    const { library, stop } = await watched();
    stop();
    stored = many(before + 140);
    ends.push(library.watch());
    await pass(0);
    expect(library.state).toMatchObject({ more: true });
    for (let n = 0; n < 5 && library.state.more; n++) await library.loadMore();
    expect(library.state.more).toBe(false);
    expect(library.state.documents.map(({ id }) => id)).toEqual(stored.map(({ id }) => id));
  }
});

test("what comes and goes in another window leaves no hole between the pages", async () => {
  stored = many(170);
  const { library } = await watched();
  stored = stored.filter(({ id }) => id !== uuid(150));
  await library.loadMore();
  stored = stored.slice(70); // more than a page is gone
  await library.loadMore();
  stored = [...Array.from({ length: 120 }, (_, n) => doc(500 - n)), ...stored];
  for (let n = 0; n < 5 && library.state.more; n++) await library.loadMore();
  expect(library.state.more).toBe(false);
  const shown = new Set(library.state.documents.map(({ id }) => id));
  expect(stored.slice(120).filter(({ id }) => !shown.has(id))).toEqual([]);
});

// --- uploads and time ---

test("many uploads in a row do not put off the next look", async () => {
  stored = [doc(1, { status: "pending" })];
  const { library } = await watched();
  server.before = async (request) => {
    if (request.method === "POST") await new Promise((done) => setTimeout(done, 2000));
    return answer(request);
  };
  await library.add(Array.from({ length: 5 }, (_, n) => file(`new${n}.md`)));
  await pass(7000);
  expect(lists()).toBeGreaterThanOrEqual(3);
});

test("files go one at a time, also when more are chosen meanwhile", async () => {
  const { library } = await watched();
  const { promise, resolve } = later<void>();
  server.before = async (request) => {
    if (request.method === "POST") await promise;
    return answer(request);
  };
  await library.add([file("a.md")]);
  await library.add([file("b.md")]);
  await pass(0);
  expect(uploads()).toBe(1);
  resolve();
  await pass(0);
  expect(uploads()).toBe(2);
});

test("nothing more is sent after the user has left", async () => {
  const { library } = await watched();
  const { promise, resolve } = later<void>();
  server.before = async (request) => {
    if (request.method === "POST") await promise;
    return answer(request);
  };
  await library.add([file("a.md"), file("b.md")]);
  await pass(0);
  library.close();
  resolve();
  await pass(0);
  expect(uploads()).toBe(1);
});

test("a file that cannot be read any more has to be chosen again", async () => {
  const { library } = await watched();
  server.before = (request) =>
    request.method === "POST" ? new TypeError("not readable") : answer(request);
  const moved = file("a.md");
  moved.slice = () => ({ arrayBuffer: () => Promise.reject(new Error("gone")) }) as unknown as Blob;
  await library.add([moved]);
  await pass(0);
  expect(library.state.uploads[0]).toMatchObject({ state: "failed", file: null });
  expect(library.state.uploads[0]?.text).toContain("重新选择");
});

test("an old list does not remove a document that has just been uploaded", async () => {
  stored = [doc(2, { status: "pending" }), doc(1)];
  const { library } = await watched();
  const old = Response.json({ documents: stored });
  const { promise, resolve } = later<Response>();
  server.before = (request) => (request.method === "GET" ? promise : answer(request));
  await pass(3000);
  await library.add([file("new.md")]);
  await pass(0);
  resolve(old);
  await pass(0);
  expect(titles(library)).toEqual(["new.md", "2.md", "1.md"]);
});

test("the result of an upload goes away with a document deleted meanwhile", async () => {
  stored = [doc(1, { status: "pending" })];
  const { library } = await watched();
  const { promise, resolve } = later<Response>();
  server.before = (request) => (request.method === "POST" ? promise : answer(request));
  await library.add([file("1.md")]);
  await pass(0);
  await library.delete(uuid(1));
  resolve(Response.json(doc(1, { status: "pending" }), { status: 202 }));
  await pass(0);
  expect(library.state).toMatchObject({ uploads: [], documents: [] });
});

// --- a document that could not be read after a change ---

test("an old list does not undo a move, and looking goes on until it is known", async () => {
  stored = [doc(1)];
  const { library } = await watched();
  const list = later<void>();
  server.before = async (request) => {
    const answered = answer(request); // what is stored by now
    if (/^\/documents\?/.test(request.path)) await list.promise;
    return request.method === "GET" && /^\/documents\/./.test(request.path)
      ? new TypeError("offline")
      : answered;
  };
  library.refresh();
  expect(await library.move(uuid(1), "resume")).toBeNull();
  expect(library.state.unsure[uuid(1)]).toContain("用途改好了");
  list.resolve();
  await pass(0);
  expect(library.state.unsure[uuid(1)]).toBeTruthy(); // that list was asked for before
  await pass(3000);
  expect(library.state.documents[0]?.collection).toBe("resume");
  expect(library.state.unsure).toEqual({});
});

test("one that is too old for the list is read by itself", async () => {
  stored = Array.from({ length: 230 }, (_, i) => doc(230 - i));
  const { library } = await watched();
  while (library.state.more) await library.loadMore();
  let offline = true;
  server.before = (request) =>
    offline && request.method === "GET" && /^\/documents\/./.test(request.path)
      ? new TypeError("offline")
      : answer(request);
  await library.move(uuid(1), "interview");
  await pass(3000);
  expect(library.state.unsure[uuid(1)]).toBeTruthy();
  offline = false;
  await pass(30_000);
  expect(library.state.documents.at(-1)?.collection).toBe("interview");
  expect(library.state.unsure).toEqual({});
  const asked = server.requests.length;
  await pass(60_000);
  expect(server.requests.length).toBe(asked); // nothing left to look for
});

test("slow answers do not make it ask again and again", async () => {
  stored = [doc(1), doc(2, { status: "pending" })];
  const { library } = await watched();
  server.before = async (request) => {
    const answered = answer(request);
    if (request.method === "GET" && /^\/documents\/./.test(request.path)) {
      await new Promise((done) => setTimeout(done, 7000));
    }
    return answered;
  };
  const moved = library.move(uuid(1), "resume");
  await pass(7000);
  expect(await moved).toBeNull();
  expect(server.count("GET", new RegExp(`^/documents/${uuid(1)}$`))).toBe(1);
  expect(library.state.documents.find(({ id }) => id === uuid(1))?.collection).toBe("resume");
});

test("one that was deleted in another window does not come back with an old list", async () => {
  stored = [doc(1)];
  const { library } = await watched();
  const list = later<void>();
  server.before = async (request) => {
    const answered = answer(request);
    if (/^\/documents\?/.test(request.path)) await list.promise;
    return answered;
  };
  library.refresh();
  stored = [];
  await library.move(uuid(1), "resume");
  list.resolve();
  await pass(0);
  expect(library.state.documents).toEqual([]);
});

/** The next answer about one document is made now, and comes when it is let go. */
function holdOne() {
  const read = later<void>();
  server.before = async (request) => {
    const answered = answer(request);
    if (request.method === "GET" && /^\/documents\/./.test(request.path)) {
      server.before = answer;
      await read.promise;
    }
    return answered;
  };
  return read.resolve;
}

test("one that is missing in the list does not come back with an older answer", async () => {
  stored = [doc(1)];
  const { library } = await watched();
  const go = holdOne();
  const moved = library.move(uuid(1), "resume");
  await pass(0);
  stored = [];
  library.refresh();
  await pass(0);
  expect(library.state.documents).toEqual([]);
  go();
  await moved;
  expect(library.state.documents).toEqual([]);
});

test("a move that failed, and that another window has made meanwhile", async () => {
  stored = [doc(1)];
  const { library } = await watched();
  const go = holdOne();
  const then = server.before;
  server.before = (request) =>
    request.method === "PATCH" ? problem(503, "database_unavailable") : then?.(request);
  const moved = library.move(uuid(1), "resume");
  await pass(0);
  stored = [doc(1, { collection: "resume" })];
  library.refresh();
  await pass(0);
  go();
  expect(await moved).toBeNull();
  expect(library.state.documents[0]?.collection).toBe("resume");
});

test("one that could not be read is looked for also when it is not in the list", async () => {
  stored = [doc(1)];
  const { library } = await watched();
  server.before = (request) =>
    request.method === "GET" && /^\/documents\/./.test(request.path)
      ? new TypeError("offline")
      : answer(request);
  await library.move(uuid(1), "resume");
  stored = [...Array.from({ length: 80 }, (_, i) => doc(90 - i)), ...stored];
  await pass(3000); // so many new ones that it is not among them
  expect(library.state.documents.some(({ id }) => id === uuid(1))).toBe(false);
  server.before = answer;
  await pass(30_000);
  expect(library.state.documents.find(({ id }) => id === uuid(1))?.collection).toBe("resume");
  expect(library.state.unsure).toEqual({});
});
