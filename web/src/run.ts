// What a run looks like: put together from its events while it goes on, or from the stored
// messages afterwards. Both give the same steps, so they are shown by the same code.

import type {
  InvocationStatus,
  RunEvent,
  RunStatus,
  StoredMessage,
  Citation,
  ToolCall,
} from "./types";

export interface ToolUse {
  key: string;
  name: string;
  arguments: string; // as JSON, or what the model has written instead
  // "unsuccessful": the stored messages do not say if it failed, was denied or is unknown.
  status: InvocationStatus | "requested" | "unsuccessful";
  result: string | null;
}

export interface Step {
  no: number;
  text: string;
  complete: boolean; // the text is the whole one
  tools: ToolUse[];
  compacted: { messages: number; results: number } | null;
  continued: string | null; // why the model had to go on after its answer
  citations: Citation[] | null; // null: not checked yet
}

export interface RunState {
  lastSeq: number;
  status: RunStatus;
  reason: string | null;
  steps: Step[];
}

export const NEW_RUN: RunState = { lastSeq: 0, status: "queued", reason: null, steps: [] };

const TERMINAL: RunStatus[] = ["succeeded", "failed", "cancelled"];
export const hasEnded = (status: RunStatus) => TERMINAL.includes(status);

/** Events that were applied before change nothing, so a replay is harmless. */
export function applyEvent(state: RunState, { seq, payload }: RunEvent): RunState {
  if (seq <= state.lastSeq) return state;
  const next = { ...state, lastSeq: seq };
  switch (payload.type) {
    case "run_status_changed":
      return { ...next, status: payload.to_status, reason: payload.reason };
    case "text_delta":
      return change(next, payload.step_no, (step) => ({ text: step.text + payload.text }));
    case "text_reset":
      return change(next, payload.step_no, () => ({ text: "", complete: false }));
    case "model_response":
      return change(next, payload.step_no, () => ({
        text: payload.content,
        complete: true,
        tools: payload.tool_calls.map(requested),
      }));
    case "tool_invocation":
      return change(next, payload.step_no, (step) => ({
        tools: step.tools.map((tool, index) =>
          index === payload.call_index
            ? { ...tool, status: payload.status, result: payload.result?.content ?? null }
            : tool,
        ),
      }));
    case "run_continued":
      return change(next, payload.step_no, () => ({ continued: payload.message }));
    case "context_compacted":
      return change(next, payload.step_no, () => ({
        compacted: { messages: payload.summarized_messages, results: payload.cleared_results },
      }));
    default:
      return next; // also what a newer server may add
  }
}

function change(state: RunState, no: number, by: (step: Step) => Partial<Step>): RunState {
  const at = state.steps.findIndex((step) => step.no === no);
  const old = state.steps[at] ?? newStep(no);
  const changed = { ...old, ...by(old) };
  const steps =
    at < 0
      ? [...state.steps, changed].sort((a, b) => a.no - b.no)
      : state.steps.with(at, changed);
  return { ...state, steps };
}

const newStep = (no: number): Step => ({
  no,
  text: "",
  complete: false,
  tools: [],
  compacted: null,
  continued: null,
  citations: null,
});

const requested = (call: ToolCall): ToolUse => ({
  key: call.id,
  name: call.name,
  arguments: call.invalid_arguments ?? visibleJson(call.arguments),
  status: "requested",
  result: null,
});

/**
 * JSON in which nothing is hidden: characters that cannot be seen, or that change the order of
 * others, are written as \uXXXX. Otherwise they could make an address look like another one.
 */
export function visibleJson(value: unknown): string {
  return JSON.stringify(value, null, 2).replace(
    /[\p{Cf}\p{Default_Ignorable_Code_Point}\p{Zl}\p{Zp}]/gu,
    (hidden) =>
      Array.from({ length: hidden.length }, (_, unit) => hidden.charCodeAt(unit))
        .map((code) => `\\u${code.toString(16).padStart(4, "0")}`)
        .join(""),
  );
}

export interface Turn {
  runId: string;
  question: string | null;
  steps: Step[];
  status: RunStatus;
  reason: string | null;
}

const NO_ANSWER = "[No answer. The run ended early:";
const AUTOMATIC = "[Automatic check, not written by the user] ";

/** The messages of a session, as one turn for each run. */
export function turns(messages: StoredMessage[]): Turn[] {
  const found: Turn[] = [];
  for (const stored of messages) {
    const { message } = stored;
    let turn = found.at(-1);
    if (turn?.runId !== stored.run_id) {
      turn = {
        runId: stored.run_id,
        question: null,
        steps: [],
        status: stored.run_status,
        reason: stored.run_status_reason,
      };
      found.push(turn);
      if (message.role === "user") {
        turn.question = message.content;
        continue;
      }
    }
    const step = turn.steps.at(-1);
    if (message.role === "assistant") {
      // The server's note for the model. What it says is shown from the status.
      if (turn.status !== "succeeded" && message.content.startsWith(NO_ANSWER)) continue;
      turn.steps.push({
        ...newStep(turn.steps.length + 1),
        text: message.content,
        complete: true,
        tools: message.tool_calls.map(requested),
        citations: stored.citations,
      });
    } else if (message.role === "tool" && step) {
      step.tools = step.tools.map((tool) =>
        tool.key === message.tool_call_id
          ? { ...tool, status: message.is_error ? "unsuccessful" : "succeeded", result: message.content }
          : tool,
      );
    } else if (message.role === "user" && step) {
      step.continued = message.content.replace(AUTOMATIC, "");
    }
  }
  return found;
}

const LIMITS: Record<string, string> = {
  steps: "步骤数",
  tokens: "token 数",
  cost: "费用",
  wall_time: "时间",
  tool_calls: "工具调用次数",
};

const MODEL_ERRORS: Record<string, string> = {
  rate_limit: "模型服务限流，请稍后再试",
  retryable: "模型服务暂时不可用，请稍后再试",
  stream_interrupted: "和模型服务的连接中断了",
  fatal: "模型服务拒绝了请求，请检查密钥、额度和配置",
  rejected: "模型服务不接受这次对话的内容",
  context_too_long: "对话太长，模型放不下",
};

/** Why there is no (complete) answer. The reason is one of core/loop.py's StopReason. */
export function explainEnd(status: RunStatus, reason: string | null): string | null {
  if (!hasEnded(status) || status === "succeeded") return null;
  const [kind = "", ...rest] = (reason ?? "").split(":");
  const detail = rest.join(":");
  switch (kind) {
    case "cancelled":
      return "已停止。";
    case "budget":
      if (detail === "daily_tokens") return "今天的 token 额度用完了，零点后可以继续。";
      return `这次回答用完了${LIMITS[detail] ?? detail}的上限，提前结束了。`;
    case "repeated_calls":
      return `模型反复用同样的参数调用 ${detail}，已停止。`;
    case "outcome_unknown":
      return `${detail} 的执行结果不明，回答没有继续。`;
    case "model_error":
      return `${MODEL_ERRORS[detail] ?? `模型出错（${detail}）`}。`;
    case "empty_response":
      return "模型没有给出内容。";
    case "output_truncated":
      return "回答达到了模型的输出长度上限，后面的被截断了。";
    case "content_filtered":
      return "回答被模型服务的内容审核拦下了。";
    case "unexpected_finish":
      return `模型意外结束了回答（${detail}）。`;
    case "context_overflow":
      return "对话太长，压缩之后模型仍放不下。请开一个新聊天。";
    case "recovery_failed":
      return "多次恢复都没有进展，已放弃。";
    default:
      return `${status === "cancelled" ? "已停止" : "回答失败了"}${reason ? `（${reason}）` : ""}。`;
  }
}
