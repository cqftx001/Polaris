import {
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { type Api, explain, PAGE } from "./api";
import type { Library } from "./library";
import { hashOf, STUDY_PAGE, type Route } from "./route";
import type { Session, Usage } from "./types";

const MOST = 200; // that the server gives at once
const POLL_MS = 10_000;

export interface Sessions {
  list: Session[];
  more: boolean;
  loading: boolean;
  problem: string | null;
  refresh: () => Promise<void>;
  loadMore: () => Promise<void>;
}

/** The conversations, the latest first. */
export function useSessions(api: Api): Sessions {
  const [list, setList] = useState<Session[]>([]);
  const [more, setMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const shown = useRef(0);
  const latest = useRef(0);
  shown.current = list.length;

  const load = useCallback(
    async (limit: number, offset: number) => {
      const request = ++latest.current;
      setLoading(true);
      try {
        const page = await api.sessions(limit, offset);
        if (request !== latest.current) return; // a newer one is on its way
        // Those that have moved to the top meanwhile come again.
        setList((old) => {
          const got = new Set(page.map((session) => session.id));
          const others = old.filter((session) => !got.has(session.id));
          return offset ? [...others, ...page] : [...page, ...others];
        });
        if (offset || page.length < limit || shown.current <= limit) {
          setMore(page.length === limit);
        }
        setProblem(null);
      } catch (error) {
        if (request === latest.current) setProblem(explain(error));
      } finally {
        if (request === latest.current) setLoading(false);
      }
    },
    [api],
  );
  const refresh = useCallback(
    () => load(Math.min(MOST, Math.max(PAGE, shown.current)), 0),
    [load],
  );
  const loadMore = useCallback(() => load(PAGE, shown.current), [load]);
  useEffect(() => void refresh(), [refresh]);
  // Only the open conversation says when its run has ended.
  const active = list.some((session) => session.active_run_id !== null);
  useEffect(() => {
    if (!active || loading) return;
    const timer = setInterval(() => !document.hidden && void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [active, loading, refresh]);
  return { list, more, loading, problem, refresh, loadMore };
}

/** The tokens of today, at once when `about` changes. As workflows and the memory use them too, and
 * the day ends at midnight, it also asks again and again. The page works as well without them. */
export function useUsage(api: Api, about: unknown): Usage | null {
  const [usage, setUsage] = useState<Usage | null>(null);
  useEffect(() => {
    let stop = new AbortController();
    const load = () => {
      if (document.hidden) return;
      stop.abort(); // so that an old answer cannot replace a newer one
      stop = new AbortController();
      const same = (a: Usage | null, b: Usage) => JSON.stringify(a) === JSON.stringify(b);
      api.usage(stop.signal).then(
        (now) => setUsage((old) => (same(old, now) ? old : now)), // the same draws nothing anew
        () => {},
      );
    };
    load();
    const timer = setInterval(load, POLL_MS);
    document.addEventListener("visibilitychange", load);
    return () => {
      stop.abort();
      clearInterval(timer);
      document.removeEventListener("visibilitychange", load);
    };
  }, [api, about]);
  return usage;
}

const inTenThousands = (tokens: number) =>
  tokens < 10_000 ? `${tokens}` : `${Number((tokens / 10_000).toFixed(1))} 万`;

function Today({ usage: { limit, used, held, cost_usd } }: { usage: Usage }) {
  const taken = used + held;
  return (
    <div className="today">
      今日 token：{inTenThousands(taken)}
      {limit !== null && ` / ${inTenThousands(limit)}`}
      {cost_usd !== null && `，约 ${Number(cost_usd).toFixed(2)} 美元`}
      {limit !== null && (
        <progress aria-label="今日 token 额度" max={limit} value={Math.min(taken, limit)} />
      )}
    </div>
  );
}

interface Props {
  usage: Usage | null;
  sessions: Sessions;
  library: Library;
  route: Route;
  current: string | null;
  open: boolean;
  onHide: () => void;
  onNew: () => void;
  onClose: (session: Session) => Promise<void>;
  onLogout: () => void;
}

export function Sidebar(props: Props) {
  const { usage, sessions, library, route, current, open, onHide, onNew, onClose, onLogout } = props;
  const uploading = useSyncExternalStore(library.subscribe, library.uploading);
  const [message, setMessage] = useState<string | null>(null);
  const panel = useRef<HTMLElement>(null);
  const narrow = useMedia("(max-width: 767px)");

  useEffect(() => {
    if (!narrow || !open) return;
    const before = document.activeElement;
    panel.current?.querySelector("button")?.focus();
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onHide();
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("keydown", onKey);
      if (before instanceof HTMLElement) before.focus();
    };
    // Not on onHide, a new function each time: only opening and closing may move the focus.
  }, [narrow, open]);

  const end = async (session: Session) => {
    setMessage(null);
    try {
      await onClose(session);
      setMessage("会话已结束，记忆开着的话，现在就会整理它的内容。再发消息会重新打开。");
    } catch (error) {
      setMessage(explain(error));
    }
  };

  return (
    <>
      {narrow && open && <div className="backdrop" onClick={onHide} />}
      <nav
        ref={panel}
        className={`sidebar ${open ? "open" : ""}`}
        aria-label="侧栏"
        inert={narrow && !open}
      >
        <button type="button" className="new" onClick={onNew}>
          ＋ 新聊天
        </button>
        <a
          href="#/memory"
          aria-current={route.view === "facts" || route.view === "notes" ? "page" : undefined}
          onClick={onHide}
        >
          记忆
        </a>
        <a
          href="#/documents"
          aria-current={route.view === "documents" ? "page" : undefined}
          onClick={onHide}
        >
          文档
          {uploading && <span className="badge">上传中</span>}
        </a>
        <a
          href={STUDY_PAGE}
          aria-current={route.view === "study" ? "page" : undefined}
          onClick={onHide}
        >
          讲义学习
        </a>
        <a
          href="#/skills"
          aria-current={route.view === "skills" ? "page" : undefined}
          onClick={onHide}
        >
          Skill
        </a>
        <h2>聊天</h2>
        <ul>
          {sessions.list.map((session) => (
            <Item
              key={session.id}
              session={session}
              current={route.view === "chat" && session.id === current}
              onOpen={onHide}
              onEnd={() => void end(session)}
            />
          ))}
          {!sessions.list.length && !sessions.loading && !sessions.problem && (
            <li className="hint">还没有聊天。</li>
          )}
          {sessions.problem && (
            <li className="warning" role="alert">
              {sessions.problem}
              <button type="button" onClick={() => void sessions.refresh()}>
                重试
              </button>
            </li>
          )}
          {sessions.more && (
            <li>
              <button
                type="button"
                disabled={sessions.loading}
                onClick={() => void sessions.loadMore()}
              >
                加载更多
              </button>
            </li>
          )}
        </ul>
        {message && (
          <p className="notice" role="status">
            {message}
            <button
              type="button"
              className="icon"
              aria-label="知道了"
              onClick={() => setMessage(null)}
            >
              ✕
            </button>
          </p>
        )}
        {usage && <Today usage={usage} />}
        <button type="button" onClick={onLogout}>
          退出
        </button>
      </nav>
    </>
  );
}

function Item({
  session,
  current,
  onOpen,
  onEnd,
}: {
  session: Session;
  current: boolean;
  onOpen: () => void;
  onEnd: () => void;
}) {
  const title = session.title?.trim() || "没有标题的聊天";
  return (
    <li className={current ? "session current" : "session"}>
      <a
        href={hashOf(session.id)}
        aria-current={current ? "page" : undefined}
        title={title}
        onClick={onOpen}
      >
        <span className="title">{title}</span>
        {session.active_run_id && <span className="badge">进行中</span>}
        {session.closed_at && <span className="badge">已结束</span>}
      </a>
      <Menu label={`“${title}”的菜单`}>
        <button type="button" role="menuitem" onClick={onEnd} disabled={session.closed_at !== null}>
          {session.closed_at ? "已经结束" : "结束会话"}
        </button>
      </Menu>
    </li>
  );
}

/** Closes on Esc, on a click elsewhere, when the focus leaves it and after a choice. */
function Menu({ label, children }: { label: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (open) list.current?.querySelector("button")?.focus();
  }, [open]);
  return (
    <div
      className="menu"
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
      }}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || !open) return;
        event.stopPropagation();
        setOpen(false);
        button.current?.focus();
      }}
    >
      <button
        ref={button}
        type="button"
        className="icon"
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        ⋯
      </button>
      {open && (
        <div
          ref={list}
          role="menu"
          tabIndex={-1}
          onClick={() => {
            setOpen(false);
            button.current?.focus();
          }}
        >
          {children}
        </div>
      )}
    </div>
  );
}

function useMedia(query: string): boolean {
  const [matches, setMatches] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const media = matchMedia(query);
    const update = () => setMatches(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);
  return matches;
}
