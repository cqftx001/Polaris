import { useCallback, useEffect, useRef, useState } from "react";
import { formatTime } from "./Approval";
import { type Api, ApiError, explain, PAGE } from "./api";
import { Dialog } from "./Dialog";
import { Markdown } from "./markdown";
import type { DailyNote, DailyNoteSummary, Fact, FactKind } from "./types";

const KINDS: Record<FactKind, string> = {
  preference: "偏好",
  profile: "个人情况",
  weak: "薄弱点",
  mastered: "已掌握",
};

export function MemoryView({ api, view }: { api: Api; view: "facts" | "notes" }) {
  return (
    <main className="memory">
      <div className="column">
        <h1>记忆</h1>
        <nav className="tabs" aria-label="记忆的种类">
          <a href="#/memory" aria-current={view === "facts" ? "page" : undefined}>
            关于你的事实
          </a>
          <a href="#/memory/notes" aria-current={view === "notes" ? "page" : undefined}>
            每日笔记
          </a>
        </nav>
        {view === "facts" ? <Facts api={api} /> : <DailyNotes api={api} />}
      </div>
    </main>
  );
}

interface Pages<T> extends PageEndProps {
  items: T[];
  change: (by: (items: T[]) => T[]) => void;
}

interface PageEndProps {
  items: unknown[];
  more: boolean;
  loading: boolean;
  problem: string | null;
  loadMore: () => void;
}

/** Starts again when `fetch` changes. An item that comes twice, as the list moves, counts once. */
export function usePages<T>(
  fetch: (offset: number, signal: AbortSignal) => Promise<T[]>,
  idOf: (item: T) => string,
): Pages<T> {
  const [items, change] = useState<T[]>([]);
  const [more, setMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [problem, setProblem] = useState<string | null>(null);
  const current = useRef(new AbortController());

  const load = useCallback(
    async (offset: number, { signal }: AbortController) => {
      setLoading(true);
      setProblem(null);
      try {
        const page = await fetch(offset, signal);
        if (signal.aborted) return;
        change((old) => {
          const known = new Set(old.map(idOf));
          return [...old, ...page.filter((item) => !known.has(idOf(item)))];
        });
        setMore(page.length === PAGE);
      } catch (error) {
        if (!signal.aborted) setProblem(explain(error));
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    },
    [fetch, idOf],
  );
  useEffect(() => {
    const request = new AbortController();
    current.current = request;
    change([]);
    setMore(false);
    void load(0, request);
    return () => request.abort();
  }, [load]);
  const loadMore = () => void load(items.length, current.current);
  return { items, more, loading, problem, loadMore, change };
}

export function PageEnd({ pages, empty }: { pages: PageEndProps; empty: string }) {
  if (pages.loading) return <p className="status">正在加载…</p>;
  if (pages.problem) {
    return (
      <p className="warning" role="alert">
        {pages.problem}
        <button type="button" onClick={pages.loadMore}>
          重试
        </button>
      </p>
    );
  }
  if (!pages.more) return pages.items.length ? null : <p className="hint">{empty}</p>;
  return (
    <button type="button" onClick={pages.loadMore}>
      加载更多
    </button>
  );
}

const factId = (fact: Fact) => fact.id;
const FILTERS = { pinned: "置顶", ...KINDS };
type Filter = keyof typeof FILTERS;

function Facts({ api }: { api: Api }) {
  const [only, setOnly] = useState<Filter | null>(null);
  const [round, setRound] = useState(0); // another one reads the list again
  const fetch = useCallback(
    (offset: number, signal: AbortSignal) => api.facts(only, offset, signal),
    [api, only, round],
  );
  const pages = usePages(fetch, factId);
  const [forgetting, setForgetting] = useState<Fact | null>(null);
  const [writing, setWriting] = useState<Fact | "new" | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const gone = (id: string) => pages.change((all) => all.filter((fact) => fact.id !== id));
  const change = async (fact: Fact, request: Promise<Fact>) => {
    setMessage(null);
    try {
      const changed = await request;
      if (only === "pinned" && !changed.pinned_at) gone(fact.id);
      else pages.change((all) => all.map((old) => (old.id === fact.id ? changed : old)));
    } catch (error) {
      const now = currentFact(error);
      if (now) {
        // It may be in the list already.
        pages.change((all) =>
          all.filter((old) => old.id !== now.id).map((old) => (old.id === fact.id ? now : old)),
        );
        setMessage("这条事实刚刚变过了，现在显示的是最新的内容。");
      } else if (error instanceof ApiError && error.status === 404) {
        gone(fact.id);
        setMessage("这条事实已经更新或删除了，重新打开这个页面可以看到新的。");
      } else setMessage(explain(error));
    }
  };

  return (
    <>
      <p className="hint">
        置顶的事实每次对话都会带上，不管问什么。其他的只在相关时带上，Polaris 也可以自己去查。
      </p>
      <button type="button" onClick={() => setWriting("new")}>
        添加一条
      </button>
      <fieldset className="kinds">
        <legend className="hidden">类型</legend>
        {[null, ...(Object.keys(FILTERS) as Filter[])].map((value) => (
          <label key={value ?? ""}>
            <input
              type="radio"
              name="kind"
              checked={only === value}
              onChange={() => setOnly(value)}
            />
            {value ? FILTERS[value] : "全部"}
          </label>
        ))}
      </fieldset>
      {message && <p role="status">{message}</p>}
      <ul className="facts">
        {pages.items.map((fact) => (
          <li key={fact.id}>
            <p>{fact.content}</p>
            <p className="hint">
              {fact.pinned_at && <span className="badge">置顶</span>}{" "}
              <span className="badge">{KINDS[fact.kind] ?? fact.kind}</span>{" "}
              {formatTime(fact.confirmed_at)} 确认
              {fact.version > 1 && ` · 第 ${fact.version} 版`}
            </p>
            {fact.tainted && (
              <p className="warning">
                ⚠ 可能来自文档或网页，而不是你说的。用到它的对话会多问几次批准。
              </p>
            )}
            <div className="actions">
              {fact.tainted && (
                <button type="button" onClick={() => void change(fact, api.confirmFact(fact.id))}>
                  确认属实
                </button>
              )}
              <button
                type="button"
                aria-label={`${fact.pinned_at ? "取消置顶" : "置顶"}：${fact.content}`}
                title={fact.tainted ? "置顶也表示你确认它属实" : undefined}
                onClick={() => void change(fact, api.pinFact(fact.id, !fact.pinned_at))}
              >
                {fact.pinned_at ? "取消置顶" : "置顶"}
              </button>
              <button
                type="button"
                aria-label={`编辑：${fact.content}`}
                onClick={() => setWriting(fact)}
              >
                编辑
              </button>
              <button
                type="button"
                aria-label={`删除：${fact.content}`}
                onClick={() => setForgetting(fact)}
              >
                删除
              </button>
            </div>
          </li>
        ))}
      </ul>
      <PageEnd pages={pages} empty="这里还没有内容。聊过几次之后，Polaris 会从对话里学到。" />
      {writing && (
        <Write
          api={api}
          fact={writing === "new" ? null : writing}
          onSaved={() => setRound((n) => n + 1)}
          onClose={() => setWriting(null)}
        />
      )}
      {forgetting && (
        <Forget
          api={api}
          fact={forgetting}
          onGone={() => gone(forgetting.id)}
          onClose={() => setForgetting(null)}
        />
      )}
    </>
  );
}

/** What holds now, if the request was about a version that has been replaced. */
function currentFact(error: unknown): Fact | null {
  if (!(error instanceof ApiError && error.code === "fact_changed")) return null;
  return error.details.current as Fact;
}

const MAX_FACT_CHARS = 1000;

function Write({
  api,
  fact,
  onSaved,
  onClose,
}: {
  api: Api;
  fact: Fact | null; // null: a new one
  onSaved: () => void;
  onClose: () => void;
}) {
  const [old, setOld] = useState(fact);
  const [content, setContent] = useState(fact?.content ?? "");
  const [kind, setKind] = useState<FactKind>(fact?.kind ?? "preference");
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const save = async () => {
    setWorking(true);
    setProblem(null);
    try {
      await (old ? api.editFact(old.id, content, kind) : api.addFact(content, kind));
      onSaved();
      onClose();
    } catch (error) {
      const now = currentFact(error);
      if (now) setOld(now);
      setProblem(
        now
          ? `这条事实刚刚变成了“${now.content}”。你写的还在，再点一次保存就会取代它。`
          : error instanceof ApiError && error.status === 404
            ? "这条事实已经删除或不再成立，不能再编辑。需要的话可以添加一条新的。"
            : explain(error),
      );
      setWorking(false);
    }
  };
  return (
    <Dialog title={fact ? "编辑这条事实" : "添加一条事实"} onClose={onClose}>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void save();
        }}
      >
        <label className="note">
          内容（一句话，单独看也能懂）
          <textarea
            rows={3}
            maxLength={MAX_FACT_CHARS}
            value={content}
            onChange={(event) => setContent(event.target.value)}
          />
        </label>
        <label className="note">
          类型
          <select value={kind} onChange={(event) => setKind(event.target.value as FactKind)}>
            {(Object.keys(KINDS) as FactKind[]).map((value) => (
              <option key={value} value={value}>
                {KINDS[value]}
              </option>
            ))}
          </select>
        </label>
        <p className="hint">
          {fact
            ? "旧内容会留在历史版本里，不再使用。想彻底去掉，请用“删除”。"
            : "保存后马上生效。不要写密码或密钥。"}
          早先的对话不会再改掉你亲手写的内容。
        </p>
        {problem && (
          <p className="warning" role="alert">
            {problem}
          </p>
        )}
        <footer>
          <button type="button" onClick={onClose}>
            取消
          </button>
          <button type="submit" className="primary" disabled={working || !content.trim()}>
            {working ? "正在保存…" : "保存"}
          </button>
        </footer>
      </form>
    </Dialog>
  );
}

function Forget({
  api,
  fact,
  onGone,
  onClose,
}: {
  api: Api;
  fact: Fact;
  onGone: () => void;
  onClose: () => void;
}) {
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const forget = async () => {
    setWorking(true);
    try {
      await api.forgetFact(fact.id).catch((error) => {
        if (!(error instanceof ApiError && error.status === 404)) throw error;
      });
      onGone();
      onClose();
    } catch (error) {
      setProblem(explain(error));
      setWorking(false);
    }
  };
  return (
    <Dialog title="删除这条事实？" onClose={onClose}>
      <blockquote>{fact.content}</blockquote>
      <ul>
        <li>它的所有版本都会删除，不能恢复。Polaris 以后也不会从对话里重新学到它。</li>
        <li>可能提到它的会话摘要和每日笔记会先停用，等模型去掉它、重新写好后才恢复。</li>
        <li>聊天记录不变：继续原来的会话时，模型仍然会看到当时的消息。</li>
        <li>数据库会保留这句话，只用来认出它、避免再次记住。</li>
      </ul>
      {problem && (
        <p className="warning" role="alert">
          {problem}
        </p>
      )}
      <footer>
        <button type="button" onClick={onClose}>
          取消
        </button>
        <button
          type="button"
          className="danger"
          disabled={working}
          onClick={() => void forget()}
        >
          {working ? "正在删除…" : "删除"}
        </button>
      </footer>
    </Dialog>
  );
}

const noteDay = (note: DailyNoteSummary) => note.day;

function DailyNotes({ api }: { api: Api }) {
  const pages = usePages(api.dailyNotes, noteDay);
  const [day, setDay] = useState<string | null>(null);
  return (
    <div className="notes">
      <div>
        <ul>
          {pages.items.map((note) => (
            <li key={note.day}>
              <button
                type="button"
                aria-pressed={note.day === day}
                onClick={() => setDay(note.day)}
              >
                {note.day}
              </button>
            </li>
          ))}
        </ul>
        <PageEnd pages={pages} empty="还没有每日笔记。一天结束之后才会写。" />
      </div>
      {day && <Note key={day} api={api} day={day} />}
    </div>
  );
}

function Note({ api, day }: { api: Api; day: string }) {
  const [note, setNote] = useState<DailyNote | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    const request = new AbortController();
    api.dailyNote(day, request.signal).then(setNote, (error) => {
      if (!request.signal.aborted) setProblem(explain(error));
    });
    return () => request.abort();
  }, [api, day]);
  return (
    <article aria-label={`${day} 的笔记`}>
      {note && <Markdown text={note.body} />}
      {note && <p className="hint">更新于 {formatTime(note.updated_at)}</p>}
      {problem && (
        <p className="warning" role="alert">
          {problem}
        </p>
      )}
      {!note && !problem && <p className="status">正在加载…</p>}
    </article>
  );
}
