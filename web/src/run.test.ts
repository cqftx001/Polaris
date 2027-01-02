import { expect, test } from "vitest";
import { applyEvent, explainEnd, NEW_RUN, type RunState, turns, visibleJson } from "./run";
import type { EventPayload, Message, RunEvent, RunStatus, StoredMessage } from "./types";

const events = (...payloads: EventPayload[]): RunEvent[] =>
  payloads.map((payload, index) => ({ run_id: "r", seq: index + 1, payload }));

const play = (list: RunEvent[], from: RunState = NEW_RUN) => list.reduce(applyEvent, from);

const call = (id: string, name: string) => ({
  id,
  name,
  arguments: { to: "ann" },
  invalid_arguments: null,
});

const tool = (index: number, status: "running" | "succeeded" | "unknown", content?: string) =>
  ({
    type: "tool_invocation",
    invocation_id: `i${index}`,
    step_no: 1,
    call_index: index,
    tool_name: "mail",
    status,
    result: content === undefined ? null : { content },
  }) as const;

const RUN = events(
  { type: "run_created" },
  { type: "run_status_changed", to_status: "running", reason: null },
  { type: "text_delta", step_no: 1, text: "Bro" },
  { type: "text_delta", step_no: 1, text: "ken" },
  { type: "text_reset", step_no: 1 },
  { type: "text_delta", step_no: 1, text: "Let me " },
  { type: "text_delta", step_no: 1, text: "se" },
  {
    type: "model_response",
    step_no: 1,
    content: "Let me see.",
    tool_calls: [call("a", "look"), call("b", "mail")],
  },
  tool(1, "running"),
  tool(1, "succeeded", "sent"),
  { type: "context_compacted", step_no: 2, summarized_messages: 4, cleared_results: 1 },
  { type: "text_delta", step_no: 2, text: "Done" },
  { type: "run_continued", step_no: 2, message: "Check it." },
);

test("text grows by step, and a reset drops it", () => {
  expect(play(RUN.slice(0, 4)).steps[0]?.text).toBe("Broken");
  expect(play(RUN.slice(0, 5)).steps[0]?.text).toBe("");
  expect(play(RUN.slice(0, 7)).steps[0]).toMatchObject({ text: "Let me se", complete: false });
});

test("the complete response wins, and results go to their calls", () => {
  const { steps, status } = play(RUN);
  expect(status).toBe("running");
  expect(steps[0]).toMatchObject({ text: "Let me see.", complete: true });
  expect(steps[0]?.tools).toMatchObject([
    { name: "look", status: "requested", result: null },
    { name: "mail", status: "succeeded", result: "sent" },
  ]);
  expect(steps[1]).toMatchObject({
    text: "Done",
    compacted: { messages: 4, results: 1 },
    continued: "Check it.",
  });
});

test("a replay and events that come twice change nothing", () => {
  const once = play(RUN);
  expect(play(RUN, once)).toBe(once);
  expect(play(RUN.flatMap((event) => [event, event]))).toEqual(once);
  for (let at = 0; at < RUN.length; at++) {
    // Connected again with an older id than the last one that has arrived.
    expect(play(RUN.slice(Math.max(0, at - 3)), play(RUN.slice(0, at)))).toEqual(once);
  }
});

test("an event of a newer server is no problem", () => {
  const unknown = { type: "news", step_no: 1 } as unknown as EventPayload;
  expect(play(events(unknown))).toEqual({ ...NEW_RUN, lastSeq: 1 });
});

function stored(
  run_id: string,
  run_status: RunStatus,
  reason: string | null,
  ...messages: Message[]
): StoredMessage[] {
  return messages.map((message, id) => ({
    id,
    run_id,
    message,
    created_at: "",
    run_status,
    run_status_reason: reason,
    citations: [],
  }));
}

test("stored messages give the same steps as the events", () => {
  const [turn, ...others] = turns(
    stored(
      "r",
      "succeeded",
      null,
      { role: "user", content: "Mail Ann" },
      {
        role: "assistant",
        content: "Let me see.",
        tool_calls: [call("a", "look"), call("b", "mail")],
      },
      { role: "tool", tool_call_id: "a", name: "look", content: "seen", is_error: false },
      { role: "tool", tool_call_id: "b", name: "mail", content: "no", is_error: true },
      { role: "assistant", content: "Done", tool_calls: [] },
      { role: "user", content: "[Automatic check, not written by the user] Check it." },
      { role: "assistant", content: "Really done", tool_calls: [] },
    ),
  );
  expect(others).toEqual([]);
  expect(turn?.question).toBe("Mail Ann");
  expect(turn?.steps.map((step) => [step.text, step.continued])).toEqual([
    ["Let me see.", null],
    ["Done", "Check it."],
    ["Really done", null],
  ]);
  expect(turn?.steps[0]?.tools).toMatchObject([
    { name: "look", status: "succeeded", result: "seen" },
    { name: "mail", status: "unsuccessful", result: "no" },
  ]);
});

test("a run without an answer shows why, and not the note for the model", () => {
  const note = "[No answer. The run ended early: cancelled]";
  const question = { role: "user", content: "Hi" } as const;
  const answer: Message = { role: "assistant", content: note, tool_calls: [] };
  const [cancelled] = turns(stored("r", "cancelled", "cancelled", question, answer));
  expect(cancelled).toMatchObject({ status: "cancelled", reason: "cancelled", steps: [] });
  // A model that writes the same words does not hide its answer.
  const [answered] = turns(stored("r", "succeeded", null, question, answer));
  expect(answered?.steps[0]?.text).toBe(note);
});

test("reasons in words", () => {
  expect(explainEnd("succeeded", null)).toBeNull();
  expect(explainEnd("running", null)).toBeNull();
  expect(explainEnd("cancelled", "cancelled")).toBe("已停止。");
  expect(explainEnd("failed", "budget:tokens")).toContain("token");
  expect(explainEnd("failed", "budget:daily_tokens")).toContain("今天");
  expect(explainEnd("failed", "model_error:fatal")).toContain("密钥");
  expect(explainEnd("failed", "output_truncated")).toContain("截断");
  expect(explainEnd("failed", "something:new")).toContain("something:new");
});

test("arguments hide nothing", () => {
  const text = visibleJson({ to: "a\u202egro.live@b\u200b", tag: "\u{e0041}", ok: "张三\n🙂" });
  expect(text).toContain("a\\u202egro.live@b\\u200b");
  expect(text).toContain("\\udb40\\udc41");
  expect(text).toContain("张三\\n🙂");
  expect(JSON.parse(text)).toEqual({
    to: "a\u202egro.live@b\u200b",
    tag: "\u{e0041}",
    ok: "张三\n🙂",
  });
});
