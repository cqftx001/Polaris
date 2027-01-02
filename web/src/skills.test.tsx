import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { FakeServer, problem, TOKEN, uuid } from "./fake-server";
import type { Comparison, LearnedSkill, LearnedSkills } from "./types";

let server: FakeServer;
let stored: LearnedSkills;
let refuse: string | null;

const side = (passed: number, tokens: number) => ({ passed, tokens });
const compared = (change: Partial<Comparison> = {}): Comparison => ({
  tasks: 3,
  without: side(1, 5200),
  with_skill: side(3, 4100),
  loaded: 2,
  verdict: "better",
  ...change,
});

function skill(n: number, change: Partial<LearnedSkill> = {}): LearnedSkill {
  const run = (passed: boolean) => ({ passed, loaded: false, tokens: 1 });
  return {
    id: uuid(n),
    name: `skill-${n}`,
    description: `做第 ${n} 件事`,
    text: `1. **第 ${n} 步**`,
    version: null,
    status: "ready",
    reason: null,
    base_id: null,
    base_version: null,
    trial_skills: [],
    trial_left_out: [],
    tools: ["run_python"],
    sources: [{ run_id: uuid(n + 100), session_id: uuid(n + 200), question: `问题 ${n}` }],
    trial: [1, 2, 3].map((task) => ({
      question: `题 ${task}`,
      expect: ["有结论"],
      without: run(task === 1),
      with_skill: run(true),
    })),
    comparison: compared(),
    uses: { runs: 0, succeeded: 0, failed: 0, other: 0, tokens: null, warning: false },
    created_at: "2026-12-29T10:00:00Z",
    ...change,
  };
}

beforeEach(() => {
  server = new FakeServer();
  stored = { learning: true, material: { usable: 0, left_out: 0 }, skills: [] };
  refuse = null;
  server.before = ({ method, path, body }) => {
    if (path === "/skills/learned") return Response.json(stored);
    const id = /^\/skills\/learned\/(.+)\/decision$/.exec(path)?.[1];
    if (!id || method !== "POST") return undefined;
    if (refuse) return problem(409, refuse);
    const status = { enable: "active", reject: "rejected", disable: "inactive" }[
      body.decision as "enable"
    ] as LearnedSkill["status"];
    const old = stored.skills.find((one) => one.id === id) as LearnedSkill;
    const now = { ...old, status, version: old.version ?? 1 };
    stored = { ...stored, skills: stored.skills.map((one) => (one === old ? now : one)) };
    return Response.json(now);
  };
  history.replaceState(null, "", "#/skills");
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function start(...skills: LearnedSkill[]) {
  stored.skills = skills;
  sessionStorage.setItem("polaris.token", TOKEN);
  render(<App />);
  await waitFor(() => expect(screen.queryByText("正在加载…")).toBeNull());
}

const section = (name: string) => within(screen.getByRole("region", { name }));
const button = (name: string) => screen.getByRole<HTMLButtonElement>("button", { name });
const decisions = () =>
  server.requests.filter(({ method }) => method === "POST").map(({ path, body }) => [path, body]);

test("a draft shows all that the decision needs, and is enabled", async () => {
  await start(skill(1));
  expect(screen.getByRole("link", { name: "Skill" }).getAttribute("aria-current")).toBe("page");
  const draft = section("等你决定");
  // The very text, not what Markdown would make of it.
  expect(draft.getByText("1. **第 1 步**").tagName).toBe("PRE");
  expect(draft.getByRole("link", { name: "问题 1" }).getAttribute("href")).toBe(`#/s/${uuid(201)}`);
  expect(draft.getByRole("row", { name: "做对 1 / 3 3 / 3" })).toBeTruthy();
  expect(draft.getByRole("row", { name: "平均 token 5200 4100" })).toBeTruthy();
  expect(draft.getByText("做对的更多。")).toBeTruthy();
  expect(draft.getByText(/仅供参考：只有 3 道题，每道每边只跑一次/)).toBeTruthy();

  fireEvent.click(button("启用：skill-1"));
  await screen.findByText(/已启用 skill-1 第 1 版/);
  expect(decisions()).toEqual([
    [`/skills/learned/${uuid(1)}/decision`, { decision: "enable" }],
  ]);
  expect(section("正在使用").getByText("还没有回答用到它。")).toBeTruthy();
  expect(screen.queryByRole("region", { name: "等你决定" })).toBeNull();
});

test("a draft that is worse is not recommended", async () => {
  await start(
    skill(1, { comparison: compared({ verdict: "worse", with_skill: side(0, 9000) }) }),
    skill(2, { comparison: compared({ verdict: "unknown", tasks: 0 }) }),
  );
  expect(screen.getByText("做对的更少。不建议启用。").className).toBe("warning");
  expect(screen.getByText(/没有一道题两边都判了分/)).toBeTruthy();
  expect(screen.getAllByRole("table")).toHaveLength(1);
});

test("rejecting asks first, as there is no way back", async () => {
  await start(skill(1));
  fireEvent.click(button("不要：skill-1"));
  fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "取消" }));
  expect(decisions()).toEqual([]);
  fireEvent.click(button("不要：skill-1"));
  fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "不要" }));
  await screen.findByText(/不要 skill-1 了/);
  expect(decisions()[0]?.[1]).toEqual({ decision: "reject" });
  expect(screen.getByText("没有用上的草稿（1）")).toBeTruthy();
});

test("versions: an improvement, what is used, and the way back", async () => {
  const uses = { runs: 9, succeeded: 4, failed: 4, other: 1, tokens: 3000, warning: true };
  const same = { name: "report" };
  await start(
    skill(3, {
      ...same,
      base_id: uuid(2),
      base_version: 2,
      trial_skills: [{ name: "mail", version: 4 }],
    }),
    skill(2, { ...same, status: "active", version: 2, base_id: uuid(1), uses }),
    skill(1, { ...same, status: "inactive", version: 1 }),
    skill(4, { status: "inactive", version: 1 }),
  );
  const draft = section("等你决定");
  expect(draft.getByText("改进第 2 版")).toBeTruthy();
  expect(draft.getByText("现在的第 2 版")).toBeTruthy();
  expect(draft.getByRole("columnheader", { name: "新版本" })).toBeTruthy();
  expect(draft.getByRole("columnheader", { name: "第 2 版" })).toBeTruthy();
  expect(draft.getByText(/两边都带着开始试跑时启用的其他 skill：mail 第 4 版。/)).toBeTruthy();
  expect(draft.queryByText(/试跑比的是/)).toBeNull();
  const active = section("正在使用");
  expect(active.getByText(/9 次回答用到它：成功 4，失败 4，没跑完或停止 1。成功的平均 3000/)).toBeTruthy();
  expect(active.getByText(/最近用到它的回答经常失败/)).toBeTruthy();
  expect(button("重新启用：skill-4")).toBeTruthy();
  fireEvent.click(button("回到这一版：report"));
  await screen.findByText(/已启用 report 第 1 版/);
});

test("it says so if the trial was about a version that is not active any more", async () => {
  const same = { name: "report" };
  await start(
    skill(3, { ...same, base_id: uuid(2), base_version: 2 }),
    skill(2, { ...same, status: "inactive", version: 2 }),
    skill(1, { ...same, status: "active", version: 1 }),
  );
  const draft = section("等你决定");
  expect(draft.getByRole("columnheader", { name: "第 2 版" })).toBeTruthy();
  expect(draft.getByText(/试跑比的是第 2 版.*正在用的是第 1 版/)).toBeTruthy();
});

test("a refused decision is explained, and the page shows what is true now", async () => {
  await start(skill(1));
  refuse = "too_many_skills";
  fireEvent.click(button("启用：skill-1"));
  await screen.findByText(/先停用一个/);
  await waitFor(() => expect(button("启用：skill-1").disabled).toBe(false));
  refuse = "conflict";
  stored = { ...stored, skills: [skill(1, { status: "rejected" })] }; // in another tab
  fireEvent.click(button("启用：skill-1"));
  await screen.findByText(/已经处理过了/);
  await waitFor(() => expect(screen.queryByRole("region", { name: "等你决定" })).toBeNull());
});

test("while there is nothing, it says why", async () => {
  stored.material = { usable: 2, left_out: 7 };
  await start();
  expect(screen.getByText("还没有草稿。")).toBeTruthy();
  expect(screen.getByText(/有 2 次回答可以当素材.*另有 7 次读过文档/)).toBeTruthy();
});

test("a trial in progress is followed, and drafts that failed a check say why", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const [first, ...others] = skill(1).trial;
  const waiting = others.map((task) => ({ ...task, without: null, with_skill: null }));
  await start(
    skill(1, { status: "testing", comparison: null, trial: first ? [first, ...waiting] : [] }),
    skill(2, { status: "testing", comparison: null, trial: [] }),
    skill(3, { status: "discarded", comparison: null, trial: [], reason: "tools" }),
  );
  expect(section("正在试跑").getByText(/已经跑完 2 \/ 6 次/)).toBeTruthy();
  expect(section("正在试跑").getByText(/正在出题/)).toBeTruthy();
  expect(screen.getByText(/写到了这些对话里没用过的工具/)).toBeTruthy();
  stored = { ...stored, learning: false, skills: [skill(1)] };
  await vi.advanceTimersByTimeAsync(10_000);
  await screen.findByRole("region", { name: "等你决定" });
  expect(screen.getByText(/关掉了自动提炼/)).toBeTruthy();
});

test("says which skills had no room in the trial, and why a draft was given up", async () => {
  await start(
    skill(1, {
      trial_skills: [{ name: "small-skill", version: 3 }],
      trial_left_out: [{ name: "long-skill", version: 1 }],
    }),
    skill(2, { status: "discarded", reason: "tokens", comparison: null }),
    skill(3, { status: "discarded", reason: "no_room", comparison: null }),
  );
  const card = screen.getByRole("region", { name: "等你决定" });
  expect(card.textContent).toContain("启用的其他 skill：small-skill 第 3 版。");
  expect(card.textContent).toContain("列表放不下，所以两边都没有带：long-skill 第 1 版。");
  expect(document.body.textContent).toContain("连续 3 天，当天可用的 token 都不够");
  expect(document.body.textContent).toContain("skill 列表放不下它");
});
