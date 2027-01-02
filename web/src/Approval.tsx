import { useEffect, useState } from "react";
import { explain } from "./api";
import type { Waiting } from "./chat";
import { Dialog } from "./Dialog";
import { visibleJson } from "./run";
import type { Args, OpenCall, PendingApproval } from "./types";

const REASONS: Record<string, string> = {
  default: "这个工具会改动外部的东西，或者被设置成每次都要问。",
  user_rule: "你给这个工具设了规则：每次都要问。",
  taint: "这个对话读过不可信的内容（网页或文档）。这次调用可能是那些内容引起的，请看清参数。",
  retry: "你选择了重新执行一次结果不明的调用。它上一次可能已经成功。",
};

// The next call appears in the same place. A double click must not answer it too.
const PAUSE_MS = 700;

const MAX_NOTE_CHARS = 4000;

/** Who sends the answers: a chat, or a lecture that waits for one of its runs. */
export interface Answers {
  lecture?: boolean; // there a program made the call, and no model reads the notes
  approve: (call: PendingApproval, decision: "approve" | "deny", note: string) => Promise<void>;
  decide: (call: OpenCall, decision: "succeeded" | "failed" | "retry", note: string) => Promise<void>;
}

type Call =
  | { kind: "approve"; key: string; call: PendingApproval }
  | { kind: "decide"; key: string; call: OpenCall };

export function openCalls(waiting: Waiting | null): Call[] {
  if (!waiting) return [];
  return [
    ...waiting.approvals.map((call) => ({
      kind: "approve" as const,
      key: `${call.invocation_id} ${call.expires_at}`,
      call,
    })),
    ...waiting.decisions.map((call) => ({
      kind: "decide" as const,
      key: `${call.invocation_id} ${call.retries}`,
      call,
    })),
  ];
}

/** Shows the calls one after the other. Closing it answers nothing. */
export function CallDialog({
  chat,
  calls,
  onClose,
}: {
  chat: Answers;
  calls: Call[];
  onClose: () => void;
}) {
  const [problem, setProblem] = useState<{ key: string; text: string } | null>(null);
  const first = calls[0];
  if (!first) return null;
  const title = first.kind === "approve" ? "要执行这个操作吗？" : "这个操作成功了吗？";
  const answer = async (send: () => Promise<void>) => {
    setProblem(null);
    try {
      await send();
    } catch (error) {
      setProblem({ key: first.key, text: explain(error) });
      throw error;
    }
  };
  return (
    <Dialog key={first.key} title={title} onClose={onClose}>
      {calls.length > 1 && <p className="hint">还有 {calls.length} 个要处理，这是第一个。</p>}
      {problem?.key === first.key && (
        <p className="warning" role="alert">
          {problem.text}
        </p>
      )}
      {first.kind === "approve" ? (
        <ApprovalForm chat={chat} call={first.call} answer={answer} />
      ) : (
        <DecisionForm chat={chat} call={first.call} answer={answer} />
      )}
    </Dialog>
  );
}

type Answer = (send: () => Promise<void>) => Promise<void>;

/** Off at first, and while an answer is on its way. */
function useButtons(answer: Answer): [boolean, (send: () => Promise<void>) => void] {
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setReady(true), PAUSE_MS);
    return () => clearTimeout(timer);
  }, []);
  const press = (send: () => Promise<void>) => {
    setReady(false);
    // After a success this form usually goes away: the run waits for something else, or goes on.
    const again = () => setReady(true);
    answer(send).then(again, again);
  };
  return [ready, press];
}

function ApprovalForm({
  chat,
  call,
  answer,
}: {
  chat: Answers;
  call: PendingApproval;
  answer: Answer;
}) {
  const [note, setNote] = useState("");
  const [ready, press] = useButtons(answer);
  return (
    <>
      <CallDetails name={call.tool_name} args={call.arguments} />
      <p>
        {chat.lecture && call.reason === "taint"
          ? "参数里有来自文档的内容，请看清再决定。"
          : (REASONS[call.reason] ?? `原因：${call.reason}`)}
      </p>
      <p className="hint">
        {deadline(call.expires_at)}之前没有回答就算拒绝。批准只对这一次、这些参数有效。
      </p>
      <Note
        label={chat.lecture ? "拒绝的理由（可选）" : "拒绝的理由（可选，会告诉模型）"}
        value={note}
        onChange={setNote}
      />
      <footer>
        <button
          type="button"
          disabled={!ready}
          onClick={() => press(() => chat.approve(call, "deny", note.trim()))}
        >
          拒绝
        </button>
        <button
          type="button"
          className="primary"
          disabled={!ready}
          onClick={() => press(() => chat.approve(call, "approve", ""))}
        >
          批准
        </button>
      </footer>
    </>
  );
}

function DecisionForm({ chat, call, answer }: { chat: Answers; call: OpenCall; answer: Answer }) {
  const [note, setNote] = useState("");
  const [ready, press] = useButtons(answer);
  return (
    <>
      <p>这个调用开始执行了，但没有收到结果。请先到它要改动的地方看一看，再告诉 Polaris。</p>
      <CallDetails name={call.tool_name} args={call.arguments} />
      {call.message && (
        <>
          <h3>目前知道的情况</h3>
          <pre className="data">{call.message}</pre>
        </>
      )}
      {call.retries > 0 && <p className="hint">你已经让它重试过 {call.retries} 次。</p>}
      <Note
        label={
          chat.lecture ? "补充说明（可选）" : "补充说明（可选，会作为结果告诉模型；重试时不用）"
        }
        value={note}
        onChange={setNote}
      />
      <footer>
        <button
          type="button"
          disabled={!ready}
          onClick={() => press(() => chat.decide(call, "retry", ""))}
          title="如果它其实已经成功，重试会再做一次"
        >
          再执行一次
        </button>
        <button
          type="button"
          disabled={!ready}
          onClick={() => press(() => chat.decide(call, "failed", note.trim()))}
        >
          没有成功
        </button>
        <button
          type="button"
          disabled={!ready}
          onClick={() => press(() => chat.decide(call, "succeeded", note.trim()))}
        >
          已经成功
        </button>
      </footer>
      <p className="hint">如果它其实已经成功，“再执行一次”会再做一遍。</p>
    </>
  );
}

function CallDetails({ name, args }: { name: string; args: Args }) {
  const text = visibleJson(args);
  return (
    <>
      <h3>
        工具 <code>{name}</code>
      </h3>
      <pre className="data" tabIndex={0} aria-label="完整参数">
        {text}
      </pre>
      {text.length > 600 && (
        <p className="hint">参数共 {text.length} 个字符，请滚动看完。</p>
      )}
    </>
  );
}

function Note({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <label className="note">
      {label}
      <textarea
        rows={2}
        maxLength={MAX_NOTE_CHARS}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
  );
}

const TIME = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" });

export const formatTime = (iso: string) => TIME.format(new Date(iso));

function deadline(iso: string): string {
  const minutes = Math.round((Date.parse(iso) - Date.now()) / 60_000);
  if (minutes <= 0) return `${formatTime(iso)}（已经到期）`;
  const left = minutes < 60 ? `${minutes} 分钟` : `${Math.round(minutes / 60)} 小时`;
  return `${formatTime(iso)}（还有 ${left}）`;
}
