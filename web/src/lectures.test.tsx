import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { FakeServer, problem, Stream, TOKEN, uuid } from "./fake-server";
import { badge, explainOver, explainSkipped, explainTrouble, unfit } from "./learning";
import { newStudyHash, parseRoute, studyHash } from "./route";
import type { Doc, LectureView, Question, Topic, WorkflowStatus } from "./types";

let server: FakeServer;
let docs: Doc[];
let lectures: LectureView[]; // newest first
let available: string[];
let streams: { lecture: string; stream: Stream }[];
let answers: { about: string; answer: unknown }[];
let refuse: Response | Error | null; // the next answer or start
const L = uuid(1);
const AT = "2026-12-27T10:00:00Z";

const topic = (title: string, change: Partial<Topic> = {}): Topic => ({
  title,
  goal: `goal of ${title}`,
  status: "open",
  ...change,
});

function lecture(change: Partial<LectureView> = {}): LectureView {
  return {
    id: L,
    name: "lecture",
    title: "Databases.md",
    status: "waiting",
    reason: null,
    created_at: AT,
    updated_at: AT,
    questions: [],
    progress: { title: "Databases.md", topics: [topic("Locks"), topic("Versions")] },
    ...change,
  };
}

const PATH: Question = {
  about: "path:1",
  kind: "path",
  topics: [
    { title: "Locks", goal: "know locks" },
    { title: "Versions", goal: "know versions" },
  ],
};

const exercise = (index: number, round = 1, change = {}): Question => ({
  about: `exercise:${index}:${round}`,
  kind: "exercise",
  topic: ["Locks", "Versions"][index] as string,
  explanation: `**explained** ${index} ${round}`,
  exercise: "text",
  question: `Why ${index}?`,
  starter: "",
  round,
  rounds: 2,
  ...change,
});

function doc(n: number, change: Partial<Doc> = {}): Doc {
  return {
    id: uuid(n),
    title: `${n}.md`,
    format: "markdown",
    size_bytes: 2048,
    status: "ready",
    problem: null,
    pages: null,
    outdated: false,
    collection: "general",
    created_at: AT,
    chunks: 3,
    ...change,
  };
}

/** What the API does with documents and workflows. */
function answer(
  { method, path, body }: FakeServer["requests"][number],
  signal?: AbortSignal,
): Response | Error | undefined {
  const query = new URLSearchParams(path.split("?")[1]);
  const offset = Number(query.get("offset"));
  const [, kind, id, part] = path.split(/[/?]/);
  if (kind === "documents") {
    if (path.startsWith("/documents?")) return Response.json({ documents: docs.slice(offset, offset + 50) });
    const found = docs.find((one) => one.id === id);
    return found ? Response.json(found) : problem(404, "not_found");
  }
  if (kind !== "workflows") return undefined;
  if (method === "POST" && refuse) {
    const answered = refuse;
    refuse = null;
    return answered;
  }
  if (path === "/workflows") {
    lectures = [lecture({ questions: [], status: "running", progress: {} }), ...lectures];
    return Response.json(lectures[0], { status: 202 });
  }
  if (path.startsWith("/workflows?")) {
    return Response.json({ available, workflows: lectures.slice(offset, offset + 50) });
  }
  const found = lectures.find((one) => one.id === id);
  if (!found) return problem(404, "not_found");
  if (part === "events") {
    const stream = new Stream(id as string, null, signal);
    streams.push({ lecture: id as string, stream });
    stream.say("state", found);
    return new Response(stream.body, { headers: { "Content-Type": "text/event-stream" } });
  }
  if (part === "answers") answers.push(body);
  return Response.json(found, { status: 202 });
}

beforeEach(() => {
  server = new FakeServer();
  server.before = answer;
  docs = [];
  lectures = [];
  available = ["lecture", "research"];
  streams = [];
  answers = [];
  refuse = null;
  sessionStorage.setItem("polaris.token", TOKEN);
});

afterEach(() => {
  vi.unstubAllGlobals();
  sessionStorage.clear();
});

const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>("button", { name });
const box = (name: string | RegExp) => screen.getByLabelText<HTMLTextAreaElement>(name);
const type = (field: HTMLElement, value: string) => fireEvent.change(field, { target: { value } });
const click = (name: string | RegExp) => fireEvent.click(button(name));

function open(hash: string): void {
  history.replaceState(null, "", hash);
  render(<App />);
}

async function visit(hash: string): Promise<void> {
  await act(async () => {
    location.hash = hash;
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  });
}

/** Opens the page of a lecture that is in this state. */
async function study(change: Partial<LectureView> = {}): Promise<void> {
  lectures = [lecture(change)];
  open(studyHash(L));
  await screen.findByRole("heading", { level: 1, name: /Databases.md/ });
}

/** The server says that this is the state now. */
async function becomes(change: Partial<LectureView>): Promise<void> {
  lectures = [lecture(change)];
  await act(async () => streams.at(-1)?.stream.say("state", lectures[0]));
}

// --- the address ---

test("only a real id in the address gets into a request", () => {
  expect(parseRoute(studyHash(L))).toEqual({ view: "study", id: L, document: null });
  expect(parseRoute(newStudyHash(L))).toEqual({ view: "study", id: null, document: L });
  for (const hash of ["#/study", "#/study/", "#/study/1", `#/study/${L}/cancel`, "#/study/../x"]) {
    expect(parseRoute(hash)).toEqual({ view: "study", id: null, document: null });
  }
});

// --- the list and the start ---

test("the list has what the server gives, page by page", async () => {
  lectures = Array.from({ length: 60 }, (_, n) =>
    lecture({ id: uuid(n + 1), title: n ? `${n}.md` : null, status: n ? "completed" : "waiting" }),
  );
  open("#/study");
  const list = await screen.findByRole("list", { name: "学习记录" });
  await waitFor(() => expect(within(list).getAllByRole("listitem")).toHaveLength(50));
  expect(within(list).getByRole("link", { name: "没有标题的讲义" }).getAttribute("href")).toBe(
    studyHash(L),
  );
  click("加载更多");
  await waitFor(() => expect(within(list).getAllByRole("listitem")).toHaveLength(60));
  expect(server.count("GET", /^\/workflows\?name=lecture&/)).toBe(2);
});

test("a server without lectures says how to have them", async () => {
  available = ["research"];
  open("#/study");
  expect(await screen.findByText(/没有开启讲义学习/)).toBeTruthy();
  expect(screen.queryByRole("button", { name: "开始学习" })).toBeNull();
});

test("a document is chosen, and nothing starts before the button", async () => {
  docs = [
    doc(11),
    doc(12, { chunks: 401 }),
    doc(13, { chunks: 0 }),
    doc(14, { status: "pending" }),
    doc(15, { status: "failed" }),
  ];
  open("#/study");
  await screen.findByRole("option", { name: "11.md" });
  const off = screen.getAllByRole<HTMLOptionElement>("option").filter((one) => one.disabled);
  expect(off.map((one) => one.textContent)).toEqual([
    "请选择文档",
    "12.md（太长，超过 400 段）",
    "13.md（没有内容）",
    "14.md（还在处理）",
    "15.md（处理失败）",
  ]);
  expect(button("开始学习").disabled).toBe(true);
  fireEvent.change(screen.getByLabelText("学哪一份"), { target: { value: uuid(11) } });
  type(box(/我的要求/), "short");
  expect(server.count("POST", /workflows/)).toBe(0);
  click("开始学习");
  await waitFor(() => expect(location.hash).toBe(studyHash(L)));
  const sent = server.requests.find(({ method }) => method === "POST");
  expect(sent?.body).toEqual({
    name: "lecture",
    input: { document_id: uuid(11), wish: "short" },
  });
});

test("a document from the address is chosen, also if it is on a later page", async () => {
  docs = Array.from({ length: 60 }, (_, n) => doc(n + 100));
  open(newStudyHash(uuid(155)));
  await waitFor(() => expect(button("开始学习").disabled).toBe(false));
  expect(screen.getByLabelText<HTMLSelectElement>("学哪一份").value).toBe(uuid(155));
  expect(server.count("POST", /workflows/)).toBe(0);
});

test("a repeated start has the same key, and another wish a new one", async () => {
  docs = [doc(11)];
  open(newStudyHash(uuid(11)));
  await waitFor(() => expect(button("开始学习").disabled).toBe(false));
  const keys = () =>
    server.requests
      .filter(({ method }) => method === "POST")
      .map(({ headers }) => headers.get("Idempotency-Key"));
  refuse = new TypeError("network"); // tried again by itself
  click("开始学习");
  await waitFor(() => expect(location.hash).toBe(studyHash(L)), { timeout: 3000 });
  expect(keys()).toHaveLength(2);
  expect(new Set(keys()).size).toBe(1);

  await visit(newStudyHash(uuid(11)));
  await waitFor(() => expect(button("开始学习").disabled).toBe(false));
  refuse = problem(422, "invalid_request");
  click("开始学习");
  expect(await screen.findByText(/这份文档不能当讲义学/)).toBeTruthy();
  type(box(/我的要求/), "other");
  click("开始学习");
  await waitFor(() => expect(keys()).toHaveLength(4));
  expect(new Set(keys()).size).toBe(3);
});

test("a start that takes long does not take the user away from another lecture", async () => {
  docs = [doc(11)];
  lectures = [lecture({ id: uuid(7), title: "Other.md" })];
  open(newStudyHash(uuid(11)));
  await waitFor(() => expect(button("开始学习").disabled).toBe(false));
  let started!: () => void;
  const wait = new Promise<void>((done) => {
    started = done;
  });
  server.before = async (request, signal) => {
    if (request.method === "POST") await wait;
    return answer(request, signal);
  };
  click("开始学习");
  await visit(studyHash(uuid(7)));
  await screen.findByRole("heading", { level: 1, name: /Other.md/ });
  await act(async () => started());
  await waitFor(() => expect(lectures).toHaveLength(2));
  await act(async () => new Promise((done) => setTimeout(done, 20)));
  expect(location.hash).toBe(studyHash(uuid(7)));
});

// --- the path ---

test("the path is accepted", async () => {
  await study({ questions: [PATH], progress: { title: "Databases.md", topics: [] } });
  expect(screen.getByText("know locks")).toBeTruthy();
  click("就按这个学");
  await waitFor(() => expect(answers).toEqual([{ about: "path:1", answer: { action: "accept" } }]));
  // An old state that comes late does not ask again.
  await becomes({ questions: [PATH], progress: { topics: [] } });
  expect(screen.queryByText("这样学可以吗？")).toBeNull();
  expect(screen.getByText(/正在准备/)).toBeTruthy();
});

test("the path is changed, and the new one is asked about", async () => {
  await study({ questions: [PATH], progress: { topics: [] } });
  expect(button("按这个意见修改").disabled).toBe(true);
  type(box(/想改的话/), "only locks");
  expect(button("就按这个学").disabled).toBe(true); // or the wish would be lost
  click("按这个意见修改");
  await waitFor(() =>
    expect(answers).toEqual([
      { about: "path:1", answer: { action: "change", request: "only locks" } },
    ]),
  );
  await becomes({ questions: [{ ...PATH, about: "path:2" }], progress: { topics: [] } });
  expect(box(/想改的话/).value).toBe("");
  expect(button("就按这个学").disabled).toBe(false);
});

test("a wish for another path stays while another page is open", async () => {
  await study({ questions: [PATH], progress: { topics: [] } });
  type(box(/想改的话/), "only locks");
  await visit("#/memory");
  await visit(studyHash(L));
  await screen.findByText("这样学可以吗？");
  expect(box(/想改的话/).value).toBe("only locks");
});

test("topics that the user has turned down are not shown as if they went on", async () => {
  await study({ questions: [PATH] });
  type(box(/想改的话/), "only locks");
  click("按这个意见修改");
  expect(await screen.findByText("正在按你的意见重新规划…")).toBeTruthy();
  expect(screen.queryByRole("navigation", { name: "知识点" })).toBeNull();
  await becomes({ questions: [{ ...PATH, about: "path:2" }] });
  click("就按这个学");
  expect(await screen.findByRole("navigation", { name: "知识点" })).toBeTruthy();
});

test("the next path is accepted in another window", async () => {
  await study({ questions: [PATH] });
  type(box(/想改的话/), "only locks");
  click("按这个意见修改");
  await screen.findByText("正在按你的意见重新规划…");
  await becomes({ questions: [{ ...PATH, about: "path:2" }] });
  await becomes({ questions: [exercise(0)] });
  expect(box("你的回答")).toBeTruthy();
});

test("all that this window sees of the new path is its first exercise", async () => {
  await study({ questions: [PATH] });
  type(box(/想改的话/), "only locks");
  click("按这个意见修改");
  await screen.findByText("正在按你的意见重新规划…");
  await becomes({ questions: [], status: "running" }); // still the old topics
  expect(screen.queryByRole("navigation", { name: "知识点" })).toBeNull();
  await becomes({ questions: [exercise(0)] });
  expect(box("你的回答")).toBeTruthy();
});

test("the answer to a wish comes after the exercises of the next path", async () => {
  await study({ questions: [PATH] });
  let arrive!: () => void;
  const wait = new Promise<void>((done) => {
    arrive = done;
  });
  server.before = async (request, signal) => {
    if (request.method === "POST") await wait;
    return answer(request, signal);
  };
  type(box(/想改的话/), "only locks");
  click("按这个意见修改");
  await becomes({ questions: [exercise(0)] });
  await act(async () => arrive());
  await waitFor(() => expect(answers).toHaveLength(1));
  await act(async () => new Promise((done) => setTimeout(done, 20)));
  expect(box("你的回答")).toBeTruthy();
});

test("the next path is accepted here, but another window was faster", async () => {
  await study({ questions: [PATH] });
  type(box(/想改的话/), "only locks");
  click("按这个意见修改");
  await screen.findByText("正在按你的意见重新规划…");
  await becomes({ questions: [{ ...PATH, about: "path:2" }] });
  refuse = problem(409, "conflict");
  click("就按这个学");
  await waitFor(() => expect(streams).toHaveLength(2));
  await becomes({ questions: [exercise(0)] });
  expect(box("你的回答")).toBeTruthy();
});

test("a wish that came too late is shown until the user has seen it", async () => {
  await study({ questions: [PATH] });
  type(box(/想改的话/), "only locks");
  refuse = problem(409, "conflict");
  click("按这个意见修改");
  await waitFor(() => expect(streams).toHaveLength(2));
  await becomes({ questions: [exercise(0)] });
  expect(screen.getByRole("alert").textContent).toContain("only locks");
  type(box("你的回答"), "x");
  click("交答案"); // to something else
  await waitFor(() => expect(answers).toHaveLength(1));
  expect(screen.getByRole("alert").textContent).toContain("only locks");
});

// --- exercises ---

test("several questions at once: each can be chosen, and each draft stays", async () => {
  await study({ questions: [exercise(0)] });
  type(box("你的回答"), "about locks");
  await becomes({ questions: [exercise(0), exercise(1)] }); // another one comes
  expect(box("你的回答").value).toBe("about locks");
  click(/^Versions/);
  expect(screen.getByText("Why 1?")).toBeTruthy();
  type(box("你的回答"), "about versions");
  await visit("#/study"); // a look at another page
  await visit(studyHash(L));
  await screen.findByText("Why 0?");
  expect(box("你的回答").value).toBe("about locks");
  click("交答案");
  await waitFor(() => expect(answers).toEqual([{ about: "exercise:0:1", answer: "about locks" }]));
  await becomes({ questions: [exercise(1)] });
  // It does not run away from the topic, but shows the way.
  click(/^去下一个：Versions/);
  expect(box("你的回答").value).toBe("about versions");
});

test("the second round begins with what was tried, and says what it can still give", async () => {
  await study({ questions: [exercise(0)] });
  expect(screen.getByText(/第 1 次，共 2 次/)).toBeTruthy();
  type(box("你的回答"), "wrong");
  click("交答案");
  await waitFor(() => expect(answers).toHaveLength(1));
  await becomes({ questions: [], status: "running" });
  expect(screen.getByText("正在处理你的回答…")).toBeTruthy();
  expect(screen.queryByText("上次的评语")).toBeNull();
  await becomes({ questions: [exercise(0, 2)] }); // from before an update, without feedback
  expect(screen.queryByText("上次的评语")).toBeNull();
  const feedback = "- `assert x`: Error <img src=x>";
  await becomes({ questions: [exercise(0, 2, { feedback })] });
  expect(screen.getByText("上次的评语")).toBeTruthy();
  expect(screen.getByText("assert x").tagName).toBe("CODE");
  expect(document.querySelector("img")).toBeNull();
  expect(screen.getByText(/最多得 60 分/)).toBeTruthy();
  expect(box("你的回答").value).toBe("wrong");
});

test("code begins with the starter, and Tab leaves the field", async () => {
  const starter = "def double(n):";
  await study({ questions: [exercise(0, 1, { exercise: "code", starter })] });
  expect(box("你的代码").value).toBe(starter);
  expect(fireEvent.keyDown(box("你的代码"), { key: "Tab" })).toBe(true); // not prevented
  type(box("你的代码"), "  ");
  expect(button("交答案").disabled).toBe(true);
});

test("the texts of the model and the document cannot bring in HTML", async () => {
  const explanation = '<img src=x onerror="alert(1)"> [a](javascript:alert(1))';
  await study({ questions: [exercise(0, 1, { explanation })] });
  expect(document.querySelector("img")).toBeNull();
  expect(document.querySelector('a[href^="javascript"]')).toBeNull();
});

test("an answer is sent once, and again only if the network failed", async () => {
  await study({ questions: [exercise(0)] });
  type(box("你的回答"), "right");
  refuse = new TypeError("network");
  click("交答案");
  expect(button("正在提交…").disabled).toBe(true);
  fireEvent.click(button("正在提交…"));
  await waitFor(() => expect(answers).toHaveLength(1), { timeout: 3000 });
  expect(server.count("POST", /answers$/)).toBe(2);
});

test("after a 409 it shows the present state, and the draft is still there", async () => {
  await study({ questions: [exercise(0)] });
  type(box("你的回答"), "mine");
  refuse = problem(409, "conflict");
  click("交答案");
  expect(await screen.findByText(/已经有别的回答了/)).toBeTruthy();
  await waitFor(() => expect(streams).toHaveLength(2));
  expect(streams[0]?.stream.signal?.aborted).toBe(true);
  await waitFor(() => expect(button("交答案").disabled).toBe(false));
  expect(box("你的回答").value).toBe("mine");
});

test("while an answer is on its way, another topic can be shown", async () => {
  await study({ questions: [exercise(0), exercise(1)] });
  type(box("你的回答"), "x");
  let refused!: () => void;
  const wait = new Promise<void>((done) => {
    refused = done;
  });
  server.before = async (request, signal) => {
    if (request.method !== "POST") return answer(request, signal);
    await wait;
    return problem(422, "invalid_request");
  };
  click("交答案");
  click(/^Versions/);
  expect(button("交答案").disabled).toBe(true); // nothing is written there yet
  click(/^Locks/);
  expect(button("正在提交…").disabled).toBe(true);
  click(/^Versions/);
  await act(async () => refused());
  click(/^Locks/);
  expect((await screen.findByRole("alert")).textContent).toContain("不符合要求");
  expect(button("交答案").disabled).toBe(false);
});

test("an answer that came too late is shown, as its question is gone", async () => {
  await study({ questions: [exercise(0)] });
  type(box("你的回答"), "mine");
  refuse = problem(409, "conflict");
  click("交答案");
  expect((await screen.findByRole("alert")).textContent).toContain("草稿还在");
  await waitFor(() => expect(streams).toHaveLength(2));
  await becomes({ questions: [], status: "running" });
  expect(screen.queryByLabelText("你的回答")).toBeNull();
  expect(screen.getByRole("alert").textContent).toContain("mine");
  click("知道了");
  expect(screen.queryByRole("alert")).toBeNull();
});

test("the focus follows, and a screen reader hears what is new", async () => {
  await study({ questions: [exercise(0), exercise(1)] });
  const status = screen.getByRole("status");
  expect(status.textContent).toBe("2 个问题等你回答。");
  type(box("你的回答"), "x");
  button("交答案").focus();
  click("交答案");
  await waitFor(() => expect(document.activeElement?.tagName).toBe("H2"));
  expect(document.activeElement?.textContent).toBe("Locks");
  expect(status.textContent).toBe("1 个问题等你回答。");
  const next = button(/^去下一个/);
  next.focus();
  fireEvent.click(next);
  expect(document.activeElement?.textContent).toBe("Versions");
  box("你的回答").focus();
  await becomes({ questions: [exercise(1), exercise(0, 2)] });
  expect(document.activeElement).toBe(box("你的回答")); // not taken away
  expect(screen.getByRole("status")).toBe(status);
});

// --- trouble ---

test("trouble is explained, with what can be done", async () => {
  const about = "sandbox:0:1:1";
  const options = ["retry", "skip"];
  const question: Question = {
    about,
    kind: "trouble",
    topic: "Locks",
    problem: "sandbox_unavailable",
    options,
  };
  await study({ questions: [question] });
  expect(screen.getByText(/沙箱现在用不了/)).toBeTruthy();
  click("跳过这个知识点");
  await waitFor(() => expect(answers).toEqual([{ about, answer: "skip" }]));
});

test("a model that does not answer while there is no path yet", async () => {
  const about = "failed:plan:1:1:1";
  const question: Question = {
    about,
    kind: "trouble",
    problem: "model_error:rate_limit",
    options: ["retry", "stop"],
  };
  await study({ questions: [question], progress: { topics: [] } });
  click("再试一次");
  await waitFor(() => expect(answers).toEqual([{ about, answer: "retry" }]));
});

test("a model that fails at a topic: it is told there", async () => {
  const failed = (index: number): Question => ({
    about: `failed:quiz:${index}:0:any:1`,
    kind: "trouble",
    problem: "context_overflow",
    options: ["retry", "stop"],
  });
  await study({ questions: [failed(1)] });
  expect(button(/^Versions/).textContent).toContain("等你决定");
  expect(button(/^Locks/).textContent).toContain("处理中");
  const panel = within(screen.getByRole("region", { name: "Versions" }));
  expect(panel.getByText(/模型放不下/).textContent).not.toContain("聊天");
  fireEvent.click(panel.getByRole("button", { name: "再试一次" }));
  await waitFor(() => expect(answers).toHaveLength(1));
});

test("a run that waits for an approval is answered at the run", async () => {
  const run = uuid(50);
  const call = {
    invocation_id: uuid(51),
    tool_name: "study__record",
    arguments: {},
    reason: "taint",
    expires_at: "2099-01-01T00:00:00Z",
  };
  const waiting = { needs_approval: [call], needs_decision: [] };
  server.before = (request, signal) => {
    if (!request.path.startsWith(`/runs/${run}`)) return answer(request, signal);
    if (request.method === "POST") waiting.needs_approval = [];
    return Response.json({ id: run, status: "paused", ...waiting });
  };
  await study({ questions: [{ about: `run:${run}`, action: "approve", run_id: run }] });
  fireEvent.click(await screen.findByRole("button", { name: "查看" }));
  expect(screen.getByRole("dialog").textContent).not.toMatch(/对话|告诉模型/);
  await waitFor(() => expect(button(/^批准|^允许/).disabled).toBe(false), { timeout: 3000 });
  click(/^批准|^允许/);
  await waitFor(() =>
    expect(server.count("POST", new RegExp(`^/runs/${run}/invocations/.*/approval$`))).toBe(1),
  );
  expect(answers).toEqual([]);
  await waitFor(() => expect(screen.queryByRole("button", { name: "查看" })).toBeNull());
});

// --- the connection ---

test("it connects again, and ends with the lecture and with the page", async () => {
  await study({ questions: [exercise(0)] });
  await act(async () => streams[0]?.stream.fail());
  await waitFor(() => expect(streams).toHaveLength(2), { timeout: 5000 });
  await becomes({ status: "completed", progress: { topics: [topic("Locks", { status: "passed" })] } });
  await act(async () => streams[1]?.stream.say("end", {}));
  expect(screen.getByText("全部学完了。")).toBeTruthy();
  await visit("#/study");
  await visit(studyHash(L));
  await waitFor(() => expect(streams).toHaveLength(3));
  await visit("#/memory");
  expect(streams[2]?.stream.signal?.aborted).toBe(true);
});

test("a lecture that is not there", async () => {
  open(studyHash(L));
  expect(await screen.findByRole("alert")).toBeTruthy();
});

// --- the end ---

test("the results have scores, feedback and why something was skipped", async () => {
  const topics = [
    topic("Locks", { status: "failed", score: 0.5, feedback: "half", question: "Why?" }),
    topic("Versions", { status: "skipped", reason: "QUIZ_UNVERIFIED", score: null }),
  ];
  await study({ status: "completed_with_skips", progress: { topics } });
  expect(screen.getByText("50 分")).toBeTruthy();
  expect(screen.getByText("half")).toBeTruthy();
  expect(screen.getByText(/60 分及格/)).toBeTruthy();
  click(/^Versions/);
  expect(screen.getByText(explainSkipped("QUIZ_UNVERIFIED"))).toBeTruthy();
  expect(screen.queryByRole("button", { name: "提前结束" })).toBeNull();
});

test("a topic skipped at the second try does not keep the first score", async () => {
  const first = { status: "skipped" as const, score: 0, feedback: "half" };
  const topics = [
    topic("Locks", { ...first, reason: "NOT_GRADED" }),
    topic("Versions", { ...first, reason: "NOT_RECORDED" }),
  ];
  await study({ status: "completed_with_skips", progress: { topics } });
  expect(screen.queryByText("0 分")).toBeNull();
  expect(screen.getByText("第一次的评语")).toBeTruthy();
  click(/^Versions/);
  expect(screen.getByText("0 分")).toBeTruthy();
});

test("it is cancelled only after a question", async () => {
  await study({ questions: [exercise(0)] });
  click("提前结束");
  expect(screen.getByText("已经记下的成绩会保留。")).toBeTruthy();
  expect(server.count("POST", /cancel$/)).toBe(0);
  click("结束");
  expect(await screen.findByText("正在结束…")).toBeTruthy();
  expect(server.count("POST", /cancel$/)).toBe(1);
  await becomes({ status: "aborted", reason: "cancelled" });
  expect(screen.getByText("你结束了这次学习。")).toBeTruthy();
  expect(button(/^Locks/).textContent).toContain("没学完");
});

test("each end and each problem has words, and an unknown one is shown as it is", () => {
  const reasons = ["cancelled", "stopped", "budget_exhausted", "no_usable_path", "document_deleted"];
  for (const reason of [...reasons, "unknown_workflow", "internal_error"]) {
    expect(explainOver({ status: "failed", reason })).not.toContain(reason);
  }
  expect(explainOver({ status: "failed", reason: "new_one" })).toContain("new_one");
  for (const reason of ["NO_EXERCISE", "QUIZ_UNVERIFIED", "NOT_GRADED", "NOT_RECORDED"]) {
    expect(explainSkipped(reason)).not.toContain(reason);
  }
  expect(explainSkipped("NEW")).toContain("NEW");
  expect(explainTrouble({ about: "record:0:1", problem: "timeout" })).toContain("timeout");
  expect(explainTrouble({ about: "failed:x", problem: "" })).toBeTruthy();
  const quota = { about: "quota:quiz:0:0:any:1:1:1", problem: "budget:daily_tokens" };
  expect(explainTrouble(quota)).toContain("零点");
  expect(badge(topic("x", { status: "new" as Topic["status"] }), undefined, true)).toBe("new");
  expect(unfit(doc(1, { chunks: 400 }))).toBeNull();
  const statuses: WorkflowStatus[] = ["completed", "completed_with_skips"];
  for (const status of statuses) expect(explainOver({ status, reason: null })).toMatch(/学完了/);
});
