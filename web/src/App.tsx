import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Api } from "./api";
import { ChatView } from "./ChatView";
import { Chat } from "./chat";
import { DocumentsView } from "./Documents";
import { LecturesView, LectureView } from "./Lectures";
import { Library } from "./library";
import { Login } from "./Login";
import { MemoryView } from "./Memory";
import { go, hashOf, NEW_CHAT, parseRoute, useHash } from "./route";
import { Sidebar, useSessions, useUsage } from "./Sidebar";
import { SkillsView } from "./Skills";
import { forgetToken, readToken, storeToken } from "./token";
import type { Session } from "./types";

export function App() {
  const [token, setToken] = useState(readToken);
  const [expired, setExpired] = useState(false);
  const current = useRef(token);
  current.current = token;
  const leave = useCallback((left: string, refused: boolean) => {
    if (current.current !== left) return; // a late answer to somebody who has left already
    // Another tab may have left before, or have stored another one since.
    if (readToken() === left) forgetToken();
    setExpired(refused);
    setToken(null);
  }, []);
  if (token === null) {
    return (
      <Login
        expired={expired}
        onToken={(value, remember) => {
          storeToken(value, remember);
          setToken(value);
        }}
      />
    );
  }
  // Everything below belongs to this user and goes away with the token.
  return <Shell key={token} token={token} onLeave={leave} />;
}

type Leave = (token: string, refused: boolean) => void;

function Shell({ token, onLeave }: { token: string; onLeave: Leave }) {
  const api = useMemo(() => new Api(token, () => onLeave(token, true)), [token, onLeave]);
  const hash = useHash();
  const route = useMemo(() => parseRoute(hash), [hash]);
  const sessions = useSessions(api);
  const usage = useUsage(api, sessions.list); // at once when a run begins or ends
  const [menu, setMenu] = useState(false); // only on narrow screens

  // By conversation, "" for a new one, or by question of a lecture. Kept while something else is
  // open.
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const setDraft = useCallback((id: string | null, change: (old: string) => string) => {
    setDrafts((old) => ({ ...old, [id ?? ""]: change(old[id ?? ""] ?? "") }));
  }, []);

  const { refresh } = sessions;
  const newChat = useCallback(
    (id: string | null) =>
      new Chat(api, id, {
        onSession: (created) => {
          // What was typed since then.
          setDrafts((old) => ({ ...old, [created]: old[""] ?? "", "": "" }));
          // Not when the user is on another page by now, e.g. the memory.
          if (parseRoute(location.hash).view === "chat") go(hashOf(created), true);
        },
        onChange: refresh,
        onUnsent: (of, text) => setDraft(of, (old) => (old ? `${text}\n\n${old}` : text)),
      }),
    [api, refresh, setDraft],
  );

  const wanted = route.view === "chat" ? route.id : undefined;
  const [chat, setChat] = useState(() => newChat(wanted ?? null));
  const serial = useRef(0);
  const show = useCallback(
    (next: Chat) => {
      chat.takeBack(); // a message that could not be sent stays in the draft
      serial.current += 1;
      setChat(next);
    },
    [chat],
  );
  useEffect(() => {
    if (wanted !== undefined && wanted !== chat.id) show(newChat(wanted));
  }, [wanted, chat, newChat, show]);
  useEffect(() => {
    void chat.open();
    return chat.dispose;
  }, [chat]);
  useEffect(() => setMenu(false), [hash]);

  // Here and not on its page, so that uploads go on while another page is open.
  const [library] = useState(() => new Library(api));
  useEffect(() => {
    library.open();
    return library.close;
  }, [library]);

  const startNew = () => {
    // Also when a first message is still on its way: that one goes on without this page.
    if (chat.id !== null || chat.state.outgoing) show(newChat(null));
    go(NEW_CHAT);
    setMenu(false);
  };
  const close = async (session: Session) => {
    const closed = await api.closeSession(session.id);
    chat.setSession(closed);
    void refresh();
  };

  return (
    <div className="shell">
      <Sidebar
        usage={usage}
        sessions={sessions}
        library={library}
        route={route}
        current={chat.id}
        open={menu}
        onHide={() => setMenu(false)}
        onNew={startNew}
        onClose={close}
        onLogout={() => onLeave(token, false)}
      />
      <div className="page">
        <button
          type="button"
          className="menu-button"
          aria-label="打开侧栏"
          aria-expanded={menu}
          onClick={() => setMenu(true)}
        >
          ☰
        </button>
        {route.view === "chat" ? (
          <ChatView
            key={serial.current}
            chat={chat}
            draft={drafts[chat.id ?? ""] ?? ""}
            onDraft={(text) => setDraft(chat.id, () => text)}
          />
        ) : route.view === "documents" ? (
          <DocumentsView api={api} library={library} onAsk={startNew} />
        ) : route.view === "skills" ? (
          <SkillsView api={api} />
        ) : route.view === "study" ? (
          route.id ? (
            <LectureView
              key={route.id}
              api={api}
              id={route.id}
              drafts={drafts}
              onDraft={(key, text) => setDraft(key, () => text)}
            />
          ) : (
            <LecturesView api={api} preselected={route.document} />
          )
        ) : (
          <MemoryView api={api} view={route.view} />
        )}
      </div>
    </div>
  );
}
