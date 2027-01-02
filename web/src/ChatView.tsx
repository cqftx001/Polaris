import {
  type KeyboardEvent,
  memo,
  type ReactNode,
  useDeferredValue,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { CallDialog, openCalls } from "./Approval";
import { MAX_MESSAGE_CHARS } from "./api";
import type { Chat, Live } from "./chat";
import { CopyButton, Markdown } from "./markdown";
import { explainEnd, hasEnded, type Step, type ToolUse, type Turn, turns } from "./run";

interface Props {
  chat: Chat;
  draft: string;
  onDraft: (text: string) => void;
}

export function ChatView({ chat, draft, onDraft }: Props) {
  const state = useSyncExternalStore(chat.subscribe, chat.snapshot);
  const { live, outgoing, messages, unfinished, notice, problem, loading } = state;
  const stored = useMemo(() => turns(messages), [messages]);
  // The run that goes on is one more turn, so that nothing jumps when it has ended.
  const all: Turn[] = stored.filter((turn) => turn.runId !== live?.runId);
  if (live) {
    const { runId, run } = live;
    const known = stored.find((turn) => turn.runId === runId)?.question ?? null;
    all.push({ ...run, runId, question: live.question ?? known });
  }

  const calls = openCalls(live?.waiting ?? null);
  const [closed, setClosed] = useState<string[]>([]);
  const showCalls = calls.some((call) => !closed.includes(call.key));

  const send = (text: string) => {
    onDraft("");
    void chat.send(text);
  };
  const empty = !all.length && !outgoing && !loading && !problem;

  return (
    <main className="chat">
      <Scroller follow={outgoing?.key ?? live?.runId ?? ""}>
        {loading && <p className="status">正在加载…</p>}
        {empty && <h1 className="welcome">今天想聊点什么？</h1>}
        {all.map((turn) => {
          const rest = unfinished[turn.runId];
          return (
            <section key={turn.runId}>
              {turn.question !== null && <Question text={turn.question} />}
              {turn.steps.map((step) => (
                <StepView key={step.no} step={step} />
              ))}
              {rest && <Unfinished step={rest} />}
              {live && turn.runId === live.runId && !hasEnded(turn.status) && (
                <Progress live={live} />
              )}
              <End reason={explainEnd(turn.status, turn.reason)} />
            </section>
          );
        })}
        {outgoing && (
          <section>
            <Question text={outgoing.text} />
            {outgoing.error ? (
              <div className="end" role="alert">
                没有发出去：{outgoing.error}
                <button type="button" onClick={chat.retry}>
                  重试
                </button>
                <button type="button" onClick={chat.takeBack}>
                  放回输入框
                </button>
              </div>
            ) : (
              <p className="status">正在发送…</p>
            )}
          </section>
        )}
        {problem && (
          <div className="end" role="alert">
            {problem}
            <button type="button" onClick={() => void chat.open()}>
              重新加载
            </button>
          </div>
        )}
      </Scroller>

      <div className="bottom">
        {notice && (
          <div className="notice" role="status">
            {notice}
            <button type="button" className="icon" aria-label="知道了" onClick={chat.dismissNotice}>
              ✕
            </button>
          </div>
        )}
        {calls.length > 0 && (
          <div className="notice">
            {calls.length} 个操作在等你{calls[0]?.kind === "approve" ? "批准" : "确认结果"}。
            <button type="button" onClick={() => setClosed([])}>
              查看
            </button>
          </div>
        )}
        <Composer
          draft={draft}
          onDraft={onDraft}
          onSend={send}
          blocked={chat.busy || outgoing !== null}
          running={live !== null && !hasEnded(live.run.status)}
          stopping={live?.stopping ?? false}
          onStop={() => void chat.stop()}
        />
      </div>
      {showCalls && (
        <CallDialog
          chat={chat}
          calls={calls}
          onClose={() => setClosed(calls.map((call) => call.key))}
        />
      )}
    </main>
  );
}

const NEAR_PX = 40;

/** Stays at the end while text arrives, unless the user scrolls up. `follow`: goes back to the
 * end when this changes to something else than "". */
function Scroller({ follow, children }: { follow: string; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);
  const lastTop = useRef(0);
  const [away, setAway] = useState(false);
  const toEnd = () => {
    const element = box.current;
    if (!element) return;
    element.scrollTop = element.scrollHeight;
    lastTop.current = element.scrollTop; // so that going up from here is seen as such
  };
  const leaveEnd = () => {
    atEnd.current = false;
    setAway(true);
  };
  useLayoutEffect(() => {
    if (!follow) return;
    atEnd.current = true;
    toEnd();
  }, [follow]);
  useEffect(() => {
    // The size of the content also changes later, when a deferred text is rendered, and that of
    // the box when a phone shows its keyboard.
    const content = box.current?.firstElementChild;
    if (!box.current || !content) return;
    const observer = new ResizeObserver(() => atEnd.current && toEnd());
    observer.observe(content);
    observer.observe(box.current);
    return () => observer.disconnect();
  }, []);
  const onScroll = () => {
    const element = box.current;
    if (!element) return;
    const left = element.scrollHeight - element.scrollTop - element.clientHeight;
    const moved = element.scrollTop - lastTop.current;
    lastTop.current = element.scrollTop;
    // Up counts at once, or the next piece of text would pull the user back. The late event of
    // toEnd(), which has not moved since, says nothing.
    if (moved < 0 && left > 2) atEnd.current = false;
    else if (moved && left < NEAR_PX) atEnd.current = true;
    setAway(!atEnd.current);
  };
  return (
    <div className="scroller">
      <div
        className="scroll"
        ref={box}
        onScroll={onScroll}
        // Before the first scroll event: text that arrives until then would undo it.
        onWheel={({ deltaY }) => deltaY < 0 && box.current?.scrollTop && leaveEnd()}
        tabIndex={0}
        role="region"
        aria-label="对话"
      >
        <div className="column">{children}</div>
      </div>
      {away && (
        <button
          type="button"
          className="to-end"
          onClick={() => {
            atEnd.current = true;
            setAway(false);
            toEnd();
          }}
        >
          ↓ 回到最新
        </button>
      )}
    </div>
  );
}

const Question = memo(function Question({ text }: { text: string }) {
  return <div className="question">{text}</div>;
});

const StepView = memo(function StepView({ step }: { step: Step }) {
  // Parsing a long text may take more than a frame. Typing and scrolling go first.
  const text = useDeferredValue(step.text);
  return (
    <>
      {step.compacted && (
        <p className="status">
          对话太长，较早的内容已压缩（{step.compacted.messages} 条消息换成了摘要，
          {step.compacted.results} 个工具结果已清理）。
        </p>
      )}
      {text && (
        <div className="answer">
          <Markdown text={text} citations={step.citations} />
          {step.complete && !step.tools.length && <CopyButton text={() => step.text} />}
        </div>
      )}
      {step.tools.map((tool) => (
        <Tool key={tool.key} tool={tool} />
      ))}
      {step.continued && (
        <details className="status">
          <summary>自动检查没有通过，模型继续回答</summary>
          <pre className="data">{step.continued}</pre>
        </details>
      )}
    </>
  );
});

function Unfinished({ step }: { step: Step }) {
  return (
    <>
      <div className="answer">
        <Markdown text={step.text} citations={null} />
      </div>
      <p className="status">这一段没有写完，服务器没有保存，刷新后就看不到了。</p>
    </>
  );
}

const STATUS: Record<ToolUse["status"], string> = {
  requested: "准备中",
  pending: "准备中",
  waiting: "另一个 Agent 在处理",
  awaiting_approval: "等你批准",
  running: "正在运行",
  succeeded: "完成",
  failed: "失败",
  denied: "已拒绝",
  unknown: "结果不明",
  unsuccessful: "没有正常完成",
};

function Tool({ tool }: { tool: ToolUse }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="tool" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>
        <code>{tool.name}</code>
        <span className={`badge badge-${tool.status}`}>{STATUS[tool.status]}</span>
      </summary>
      {open && (
        <>
          <h3>参数</h3>
          <pre className="data">{tool.arguments}</pre>
          <h3>结果</h3>
          <pre className="data">{tool.result ?? "（还没有）"}</pre>
        </>
      )}
    </details>
  );
}

function End({ reason }: { reason: string | null }) {
  return reason && <div className="end">{reason}</div>;
}

function Progress({ live }: { live: Live }) {
  let text = "正在回答…";
  if (!live.connected) text = "连接断开了，正在重连…";
  else if (live.stopping) text = "正在停止…（正在运行的工具会先做完）";
  else if (live.run.status === "queued") text = "正在排队…";
  else if (live.run.status === "waiting") text = "另一个 Agent 正在查资料…";
  else if (live.run.status === "paused") text = "等你批准…";
  else if (live.run.status === "needs_attention") text = "等你确认一个操作的结果…";
  return (
    <p className="status working" role="status">
      {text}
    </p>
  );
}

/** Not while an input method composes: there, Enter picks a word. Safari ends the composition
 * before it reports the key, but still with the code 229. */
export function sends(event: KeyboardEvent): boolean {
  const { isComposing, keyCode } = event.nativeEvent;
  return event.key === "Enter" && !event.shiftKey && !isComposing && keyCode !== 229;
}

interface ComposerProps {
  draft: string;
  onDraft: (text: string) => void;
  onSend: (text: string) => void;
  blocked: boolean;
  running: boolean;
  stopping: boolean;
  onStop: () => void;
}

function Composer(props: ComposerProps) {
  const { draft, onDraft, onSend, blocked, running, stopping, onStop } = props;
  const input = useRef<HTMLTextAreaElement>(null);
  useLayoutEffect(() => {
    const element = input.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${element.scrollHeight}px`;
  }, [draft]);
  const focusInput = () => {
    // Not on a phone, where it would open the keyboard.
    if (matchMedia("(pointer: fine)").matches) input.current?.focus();
  };
  useEffect(focusInput, []);
  const text = draft.trim();
  const length = Array.from(text).length; // as Python counts
  const tooLong = length > MAX_MESSAGE_CHARS;
  const ready = text !== "" && !tooLong && !blocked;
  const send = () => {
    if (!ready) return;
    onSend(text);
    focusInput(); // the button goes away
  };
  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
    >
      <textarea
        ref={input}
        rows={1}
        value={draft}
        placeholder="给 Polaris 发消息"
        aria-label="消息。Enter 发送，Shift+Enter 换行"
        onChange={(event) => onDraft(event.target.value)}
        onKeyDown={(event) => {
          if (!sends(event)) return;
          event.preventDefault();
          send();
        }}
      />
      {tooLong && (
        <span className="warning">
          {length} / {MAX_MESSAGE_CHARS} 字，太长了
        </span>
      )}
      {running ? (
        <StopButton stopping={stopping} onStop={onStop} />
      ) : (
        <button type="submit" className="primary" disabled={!ready}>
          发送
        </button>
      )}
    </form>
  );
}

const STOP_PAUSE_MS = 500;

/** Appears where the button to send was. A double click on that one must not stop the answer. */
function StopButton({ stopping, onStop }: { stopping: boolean; onStop: () => void }) {
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setReady(true), STOP_PAUSE_MS);
    return () => clearTimeout(timer);
  }, []);
  return (
    <button type="button" onClick={onStop} disabled={stopping || !ready}>
      {stopping ? "正在停止" : "■ 停止"}
    </button>
  );
}
