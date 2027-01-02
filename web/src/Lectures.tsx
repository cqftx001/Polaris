import { useCallback, useEffect, useRef, useState } from "react";
import { type Answers, CallDialog, formatTime, openCalls } from "./Approval";
import { type Api, ApiError, explain, newKey, persist } from "./api";
import type { Waiting } from "./chat";
import { Dialog } from "./Dialog";
import { followLecture } from "./follow";
import {
  badge,
  explainOver,
  explainSkipped,
  explainTrouble,
  MAX_ANSWER_CHARS,
  MAX_WISH_CHARS,
  OPTIONS,
  over,
  percent,
  STATUS,
  topicOf,
  unfit,
} from "./learning";
import { visibleName } from "./library";
import { Markdown } from "./markdown";
import { PageEnd, usePages } from "./Memory";
import { go, STUDY_PAGE, studyHash } from "./route";
import type {
  Doc,
  Json,
  LectureView as Lecture,
  Question,
  Topic,
  WorkflowSummary,
} from "./types";

const ACCEPT = { action: "accept" };

type Of<K> = Extract<Question, { kind: K }>;

// --- all of them ---

const summaryId = (lecture: WorkflowSummary) => lecture.id;
const nameOf = (lecture: WorkflowSummary) =>
  lecture.title ? visibleName(lecture.title) : "没有标题的讲义";

export function LecturesView({ api, preselected }: { api: Api; preselected: string | null }) {
  const [available, setAvailable] = useState(true);
  const fetch = useCallback(
    async (offset: number, signal: AbortSignal) => {
      const { available: names, workflows } = await api.lectures(offset, signal);
      if (!signal.aborted) setAvailable(names.includes("lecture"));
      return workflows;
    },
    [api],
  );
  const pages = usePages(fetch, summaryId);
  return (
    <main className="lectures">
      <div className="column">
        <h1>讲义学习</h1>
        <p>
          Polaris 把一份文档分成几个知识点，逐个讲解、出题、判分。没过关会换个讲法再讲一遍，成绩记进复习计划。
        </p>
        {available ? (
          <StartForm key={preselected} api={api} preselected={preselected} />
        ) : (
          <p className="warning">
            这个服务器没有开启讲义学习。请在 config/workflows.toml 的 [workflows] 下面加一行{" "}
            <code>lecture = "packs.study.lecture:Lecture"</code>
            （如果设了 POLARIS_WORKFLOWS_CONFIG，就改它指向的文件），然后重新启动。
          </p>
        )}
        <h2>学过的</h2>
        <ul className="cards" aria-label="学习记录">
          {pages.items.map((lecture) => (
            <li key={lecture.id}>
              <p>
                <a href={studyHash(lecture.id)}>
                  <bdi>{nameOf(lecture)}</bdi>
                </a>{" "}
                <span className={`badge badge-${lecture.status}`}>
                  {STATUS[lecture.status] ?? lecture.status}
                </span>
              </p>
              <p className="hint">{formatTime(lecture.created_at)} 开始</p>
            </li>
          ))}
        </ul>
        <PageEnd pages={pages} empty="还没有学过讲义。" />
      </div>
    </main>
  );
}

const docId = (doc: Doc) => doc.id;

function StartForm({ api, preselected }: { api: Api; preselected: string | null }) {
  const pages = usePages(api.documentPage, docId);
  const [extra, setExtra] = useState<Doc | null>(null); // it may be on a later page
  const [chosen, setChosen] = useState(preselected ?? "");
  const [wish, setWish] = useState("");
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  // The same for each attempt with the same input, so that it starts once.
  const sent = useRef({ input: "", key: "" });
  const here = useRef(true);
  useEffect(() => {
    here.current = true;
    return () => {
      here.current = false;
    };
  }, []);

  useEffect(() => {
    if (!preselected) return;
    const request = new AbortController();
    api.document(preselected, request.signal).then(setExtra, (error) => {
      if (!request.signal.aborted) setProblem(explainStart(error));
    });
    return () => request.abort();
  }, [api, preselected]);

  const known = pages.items.some(({ id }) => id === extra?.id);
  const docs = extra && !known ? [extra, ...pages.items] : pages.items;
  const doc = docs.find(({ id }) => id === chosen);
  const reason = doc && unfit(doc);

  const start = async (document: string) => {
    setWorking(true);
    setProblem(null);
    const input = JSON.stringify([document, wish]);
    if (sent.current.input !== input) sent.current = { input, key: newKey() };
    const { key } = sent.current;
    try {
      const lecture = await persist(() => api.startLecture(document, wish, key));
      if (here.current) go(studyHash(lecture.id)); // or the user is on another page by now
    } catch (error) {
      setProblem(explainStart(error));
      setWorking(false);
    }
  };

  return (
    <form
      className="start"
      onSubmit={(event) => {
        event.preventDefault();
        if (doc && !reason && !working) void start(doc.id);
      }}
    >
      <label className="note">
        学哪一份
        <select value={doc ? chosen : ""} onChange={(event) => setChosen(event.target.value)}>
          <option value="" disabled>
            请选择文档
          </option>
          {docs.map((one) => {
            const why = unfit(one);
            return (
              <option key={one.id} value={one.id} disabled={why !== null}>
                {visibleName(one.title)}
                {why && `（${why}）`}
              </option>
            );
          })}
        </select>
      </label>
      {reason && <Warning text={`这份文档不能当讲义学：${reason}。`} />}
      <PageEnd pages={pages} empty="还没有文档。" />
      {!pages.loading && !pages.problem && !docs.some((one) => !unfit(one)) && (
        <p className="hint">
          没有能学的文档。请先到<a href="#/documents">文档</a>页上传。
        </p>
      )}
      <label className="note">
        我的要求（可选，例如“讲短一点，我会 Python”）
        <textarea
          rows={2}
          maxLength={MAX_WISH_CHARS}
          value={wish}
          onChange={(event) => setWish(event.target.value)}
        />
      </label>
      <p className="hint">
        会用掉模型额度：规划路径一次，之后每个知识点至少两三次。路径要你确认之后才开始讲。
      </p>
      {problem && <Warning text={problem} />}
      <button type="submit" className="primary" disabled={working || !doc || Boolean(reason)}>
        {working ? "正在开始…" : "开始学习"}
      </button>
    </form>
  );
}

function explainStart(error: unknown): string {
  if (error instanceof ApiError && error.status === 422) {
    return "这份文档不能当讲义学：可能还没处理好，或者太长。太长的可以拆成几份再上传。";
  }
  if (error instanceof ApiError && error.status === 404) {
    return "这份文档已经删除，或者这个服务器没有开启讲义学习。";
  }
  return explain(error);
}

// --- one of them ---

interface Props {
  api: Api;
  id: string;
  drafts: Record<string, string>;
  onDraft: (key: string, text: string) => void;
}

/** What is known of an answer on its way. It outlives the form, as another topic may be shown. */
interface Sending {
  working: boolean;
  problem: string | null;
}
const IDLE: Sending = { working: false, problem: null };

interface Asked<Q> {
  question: Q;
  sending: Sending;
  onAnswer: (answer: Json) => void;
}

export function LectureView({ api, id, drafts, onDraft }: Props) {
  const [lecture, setLecture] = useState<Lecture | null>(null);
  const [connected, setConnected] = useState(true);
  const [problem, setProblem] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  // What the user has answered is not asked any more, also if the connection is away.
  const [answered, setAnswered] = useState<string[]>([]);
  const [sendings, setSendings] = useState<Record<string, Sending>>({});
  const [refused, setRefused] = useState<{ about: string; text: string } | null>(null);
  const [changed, setChanged] = useState(false); // the user wanted another path
  // The question about a path that the user has turned down, as long as the server may still show
  // that path. Only what the server says ends it: the next path can be accepted in another window.
  const [turnedDown, setTurnedDown] = useState<string | null>(null);
  const [ending, setEnding] = useState(false); // the dialog
  const [ended, setEnded] = useState(false); // the server has been told
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    const life = new AbortController();
    const { signal } = life;
    setProblem(null);
    const show = (state: Lecture) => {
      setLecture(state);
      setTurnedDown((old) => {
        const gone = !state.progress.topics?.length;
        return gone || state.questions.some(({ about }) => about !== old) ? null : old;
      });
    };
    followLecture(api, id, show, setConnected, signal).catch((error) => {
      if (!signal.aborted) setProblem(explain(error));
    });
    return () => life.abort();
  }, [api, id, attempt]);

  // A button that goes away takes the focus with it. Then it goes to what is shown now, but not if
  // the user has it somewhere else already.
  const page = useRef<HTMLDivElement>(null);
  const [moves, setMoves] = useState(0);
  const keepFocus = () => setMoves((old) => old + 1);
  useEffect(() => {
    if (!moves || (document.activeElement ?? document.body) !== document.body) return;
    const heading =
      page.current?.querySelector<HTMLElement>("section h2") ?? page.current?.querySelector("h1");
    heading?.focus();
  }, [moves]);

  const send = async (question: Question, answer: Json): Promise<void> => {
    const { about } = question;
    const now = (sending: Sending) => setSendings((old) => ({ ...old, [about]: sending }));
    setRefused((old) => (old?.about === about ? null : old));
    now({ working: true, problem: null });
    try {
      await persist(() => api.answerLecture(id, about, answer));
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 409)) {
        now({ working: false, problem: explain(error) });
        return;
      }
      // Answered in another window, or it ends. What it asks now comes with a new connection.
      now(IDLE); // the same question may still be there
      setRefused({ about, text: textOf(question, answer) });
      setAttempt((old) => old + 1);
      return;
    }
    if (question.kind === "path") {
      setChanged(answer !== ACCEPT);
      setTurnedDown(answer === ACCEPT ? null : about);
    }
    keepFocus();
    setAnswered((old) => [...old, about]);
  };
  const asked = <Q extends Question>(question: Q): Asked<Q> => ({
    question,
    sending: sendings[question.about] ?? IDLE,
    onAnswer: (answer) => void send(question, answer),
  });

  const questions = (lecture?.questions ?? []).filter(({ about }) => !answered.includes(about));
  const path = questions.find((question): question is Of<"path"> => question.kind === "path");
  const open = lecture !== null && !over(lecture.status);
  // Not those of a path that the user has turned down.
  // Any other question is about the next one, also if it came before the answer to `send`.
  const old =
    open && turnedDown && !lecture.questions.some(({ about }) => about !== turnedDown);
  const topics = (!old && lecture?.progress.topics) || [];
  const questionOf = (topic: Topic) => questions.find((one) => topicOf(one, topics) === topic);
  const others = questions.filter((one) => one !== path && !topicOf(one, topics));
  // It stays where the user is, and does not run ahead to the next topic after an answer.
  const waiting = topics.find(questionOf);
  const shown = topics.find(({ title }) => title === selected);
  const first = waiting ?? topics[0];
  useEffect(() => {
    if (!shown && waiting) setSelected(waiting.title);
  }, [shown, waiting]);
  const current = shown ?? first;
  const currentQuestion = current && questionOf(current);
  const next = topics.find((topic) => topic !== current && questionOf(topic));
  const draftKey = (about: string) => `${id} ${about}`;
  const stillAsked = questions.some(({ about }) => about === refused?.about);
  let news = "";
  if (open && !ended) {
    if (questions.length) news = `${questions.length} 个问题等你回答。`;
    else if (changed && !topics.length) news = "正在按你的意见重新规划…";
    else if (topics.some(({ status }) => status !== "open") || answered.some(isExercise)) {
      news = "正在处理你的回答…";
    } else news = "正在准备，通常要一两分钟。可以离开这个页面，过一会儿再回来。";
  }

  return (
    <main className="lectures">
      <div className="column" ref={page}>
        <p>
          <a href={STUDY_PAGE}>← 全部讲义</a>
        </p>
        {!lecture && !problem && <p className="status">正在加载…</p>}
        {lecture && (
          <h1 tabIndex={-1}>
            <bdi>{nameOf(lecture)}</bdi>{" "}
            <span className={`badge badge-${lecture.status}`}>
              {STATUS[lecture.status] ?? lecture.status}
            </span>
          </h1>
        )}
        {problem && (
          <Warning text={problem} onRetry={() => setAttempt((old) => old + 1)} />
        )}
        {refused && (
          <div className="notice" role="alert">
            <span>
              这个问题已经有别的回答了，或者学习正在结束。你刚才的回答没有交上去
              {!refused.text ? "。" : stillAsked ? "，草稿还在。" : "，内容是："}
            </span>
            {refused.text && !stillAsked && <pre className="data">{refused.text}</pre>}
            <button type="button" onClick={() => setRefused(null)}>
              知道了
            </button>
          </div>
        )}
        {!connected && !problem && <p className="notice">连接断开了，正在重连…</p>}
        {lecture && !open && <p className="end">{explainOver(lecture)}</p>}
        {open && ended && <p className="end">正在结束…</p>}
        {/* Always there, or a screen reader would not say what is new in it. */}
        <p className={questions.length || !news ? "hidden" : "status working"} role="status">
          {news}
        </p>

        {path && (
          <PathForm
            key={path.about}
            {...asked(path)}
            draft={drafts[draftKey(path.about)] ?? ""}
            onDraft={(text) => onDraft(draftKey(path.about), text)}
          />
        )}
        {others.map((question) => (
          <Other key={question.about} api={api} {...asked(question)} />
        ))}
        {!path && current && (
          <div className="lecture">
            <nav aria-label="知识点">
              <ol>
                {topics.map((topic) => (
                  <li key={topic.title}>
                    <button
                      type="button"
                      aria-pressed={topic === current}
                      onClick={() => setSelected(topic.title)}
                    >
                      {topic.title}{" "}
                      <span className={`badge badge-${topic.status}`}>
                        {badge(topic, questionOf(topic), open)}
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </nav>
            <TopicPanel
              key={current.title}
              topic={current}
              asked={currentQuestion && asked(currentQuestion)}
              open={open && !ended}
              draftKey={draftKey}
              drafts={drafts}
              onDraft={onDraft}
            />
            {next && !currentQuestion && (
              <button
                type="button"
                className="primary"
                onClick={() => {
                  keepFocus();
                  setSelected(next.title);
                }}
              >
                去下一个：{next.title}
              </button>
            )}
          </div>
        )}
        {open && !ended && (
          <p>
            <button type="button" onClick={() => setEnding(true)}>
              提前结束
            </button>
          </p>
        )}
      </div>
      {ending && (
        <EndDialog
          end={async () => {
            await persist(() => api.cancelLecture(id));
            setEnded(true);
          }}
          onClose={() => setEnding(false)}
        />
      )}
    </main>
  );
}

/** What the user has written for it. */
function textOf(question: Question, answer: Json): string {
  if (question.kind === "exercise") return String(answer);
  const wish = question.kind === "path" && answer !== ACCEPT;
  return wish ? String((answer as { request: string }).request) : "";
}

const isExercise = (about: string) => about.startsWith("exercise:");

interface Draft {
  draft: string;
  onDraft: (text: string) => void;
}

function PathForm({ question, sending, onAnswer, draft, onDraft }: Asked<Of<"path">> & Draft) {
  const { working, problem } = sending;
  return (
    <section aria-label="学习路径">
      <h2 tabIndex={-1}>这样学可以吗？</h2>
      <ol className="path">
        {question.topics.map((topic) => (
          <li key={topic.title}>
            {topic.title}
            <p className="hint">{topic.goal}</p>
          </li>
        ))}
      </ol>
      <label className="note">
        想改的话，说说怎么改（例如“第 2 个和第 3 个合并”）
        <textarea
          rows={2}
          maxLength={MAX_WISH_CHARS}
          value={draft}
          onChange={(event) => onDraft(event.target.value)}
        />
      </label>
      {problem && <Warning text={problem} />}
      <div className="actions">
        <button
          type="button"
          disabled={working || !draft.trim()}
          onClick={() => onAnswer({ action: "change", request: draft })}
        >
          按这个意见修改
        </button>
        <button
          type="button"
          className="primary"
          // Or a wish that was typed would be lost without a word.
          disabled={working || Boolean(draft.trim())}
          onClick={() => onAnswer(ACCEPT)}
        >
          就按这个学
        </button>
      </div>
    </section>
  );
}

interface TopicProps {
  topic: Topic;
  asked: Asked<Question> | undefined;
  open: boolean;
  draftKey: (about: string) => string;
  drafts: Record<string, string>;
  onDraft: (key: string, text: string) => void;
}

function TopicPanel({ topic, asked, open, draftKey, drafts, onDraft }: TopicProps) {
  const question = asked?.question;
  if (asked && question?.kind === "exercise") {
    // The second time, with what the user has tried first.
    const before = drafts[draftKey(question.about.replace(/\d+$/, "1"))];
    const key = draftKey(question.about);
    return (
      <Exercise
        {...asked}
        key={question.about}
        question={question}
        draft={drafts[key] ?? before ?? question.starter}
        onDraft={(text) => onDraft(key, text)}
      />
    );
  }
  return (
    <section aria-label={topic.title}>
      <h2 tabIndex={-1}>{topic.title}</h2>
      <p className="hint">{topic.goal}</p>
      {asked && question?.kind === "trouble" && (
        <Trouble {...asked} key={question.about} question={question} />
      )}
      {topic.status === "open" ? (
        open && !question && <p className="status">正在处理这个知识点…</p>
      ) : (
        <Result topic={topic} />
      )}
    </section>
  );
}

function Result({ topic }: { topic: Topic }) {
  const { status, reason, feedback, explanation, question } = topic;
  // Skipped at the second try, it still has what the first one gave, which counts for nothing.
  const graded = status !== "skipped" || reason === "NOT_RECORDED";
  const score = graded ? topic.score : null;
  return (
    <>
      {status === "skipped" && <Warning text={explainSkipped(reason)} />}
      {typeof score === "number" && (
        <p>
          得分：<strong>{percent(score)}</strong>
          <span className="hint">（60 分及格；第二次才过关的，最多 60 分）</span>
        </p>
      )}
      {feedback && (
        <>
          <h3>{graded ? "评语" : "第一次的评语"}</h3>
          <Markdown text={feedback} />
        </>
      )}
      {question && (
        <>
          <h3>练习</h3>
          <Markdown text={question} />
        </>
      )}
      {explanation && (
        <>
          <h3>讲解</h3>
          <Markdown text={explanation} />
        </>
      )}
    </>
  );
}

function Exercise(props: Asked<Of<"exercise">> & Draft) {
  const { question, sending, onAnswer, draft, onDraft } = props;
  const { working, problem } = sending;
  const code = question.exercise === "code";
  const again = question.round > 1;
  return (
    <section aria-label={question.topic}>
      <h2 tabIndex={-1}>{question.topic}</h2>
      {again && <p className="notice">上次还没过关。下面换了个讲法，再试一次，这次最多得 60 分。</p>}
      {question.feedback && (
        <>
          <h3>上次的评语</h3>
          <Markdown text={question.feedback} />
        </>
      )}
      {again && <h3>讲解</h3>}
      <Markdown text={question.explanation} />
      <h3>练习{code && "（Python）"}</h3>
      <Markdown text={question.question} />
      <label className="note">
        你的{code ? "代码" : "回答"}
        <textarea
          className={code ? "code-input" : undefined}
          rows={code ? 10 : 5}
          maxLength={MAX_ANSWER_CHARS}
          value={draft}
          spellCheck={!code}
          autoCapitalize={code ? "off" : undefined}
          onChange={(event) => onDraft(event.target.value)}
        />
      </label>
      <p className="hint">
        第 {question.round} 次，共 {question.rounds} 次机会。交了就不能改。
      </p>
      {problem && <Warning text={problem} />}
      <button
        type="button"
        className="primary"
        disabled={working || !draft.trim()}
        onClick={() => onAnswer(draft)}
      >
        {working ? "正在提交…" : "交答案"}
      </button>
    </section>
  );
}

function Other({ api, question, ...rest }: Asked<Question> & { api: Api }) {
  if (question.kind === "trouble") return <Trouble question={question} {...rest} />;
  if ("run_id" in question) return <RunCalls api={api} run={question.run_id} />;
  return null;
}

function Trouble({ question, sending, onAnswer }: Asked<Of<"trouble">>) {
  const { working, problem } = sending;
  return (
    <section className="notice" aria-label="出了问题">
      <span>{explainTrouble(question)}</span>
      {question.options.map((option) => (
        <button
          key={option}
          type="button"
          disabled={working}
          onClick={() => onAnswer(option)}
        >
          {OPTIONS[option] ?? option}
        </button>
      ))}
      {problem && <Warning text={problem} />}
    </section>
  );
}

/** A run of the lecture waits for an approval or a decision, like one of a conversation. */
function RunCalls({ api, run }: { api: Api; run: string }) {
  const [waiting, setWaiting] = useState<Waiting | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const load = useCallback(
    async (signal?: AbortSignal) => {
      setProblem(null);
      try {
        const view = await persist(() => api.run(run, signal), signal);
        if (signal?.aborted) return;
        setWaiting({ approvals: view.needs_approval, decisions: view.needs_decision });
      } catch (error) {
        if (!signal?.aborted) setProblem(explain(error));
      }
    },
    [api, run],
  );
  useEffect(() => {
    const life = new AbortController();
    void load(life.signal);
    return () => life.abort();
  }, [load]);

  const answer = async (send: () => Promise<unknown>) => {
    try {
      await send();
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) await load(); // decided elsewhere
      throw error;
    }
    await load();
  };
  const answers: Answers = {
    lecture: true,
    approve: (call, decision, note) =>
      answer(() => api.approve(run, call.invocation_id, { decision, note })),
    decide: (call, decision, note) =>
      answer(() =>
        api.decide(run, call.invocation_id, { decision, retries: call.retries, note }),
      ),
  };
  const calls = openCalls(waiting);
  return (
    <>
      {problem && <Warning text={problem} onRetry={() => void load()} />}
      {calls.length > 0 && (
        <p className="notice">
          有 {calls.length} 个操作等你决定。
          <button type="button" onClick={() => setOpen(true)}>
            查看
          </button>
        </p>
      )}
      {open && calls.length > 0 && (
        <CallDialog chat={answers} calls={calls} onClose={() => setOpen(false)} />
      )}
    </>
  );
}

function EndDialog({ end, onClose }: { end: () => Promise<void>; onClose: () => void }) {
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const press = async () => {
    setWorking(true);
    setProblem(null);
    try {
      await end();
      onClose();
    } catch (error) {
      setProblem(explain(error));
      setWorking(false);
    }
  };
  return (
    <Dialog title="提前结束这次学习？" onClose={onClose}>
      <ul>
        <li>没学完的知识点不会再继续，以后也不能接着学，只能重新开始。</li>
        <li>已经记下的成绩会保留。</li>
      </ul>
      {problem && <Warning text={problem} />}
      <footer>
        <button type="button" onClick={onClose}>
          继续学
        </button>
        <button
          type="button"
          className="danger"
          disabled={working}
          onClick={() => void press()}
        >
          {working ? "正在结束…" : "结束"}
        </button>
      </footer>
    </Dialog>
  );
}

function Warning({ text, onRetry }: { text: string; onRetry?: () => void }) {
  return (
    <p className="warning" role="alert">
      {text}
      {onRetry && (
        <button type="button" onClick={onRetry}>
          重试
        </button>
      )}
    </p>
  );
}
