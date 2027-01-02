import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { formatTime } from "./Approval";
import { type Api, explain } from "./api";
import { Dialog } from "./Dialog";
import { unfit } from "./learning";
import {
  explainProblem,
  type Library,
  MAX_FILE_MB,
  SUFFIXES,
  type Upload,
  visibleName,
} from "./library";
import { PageEnd } from "./Memory";
import { newStudyHash } from "./route";
import type { Collection, Doc } from "./types";

const FORMATS: Record<string, string> = { markdown: "Markdown", pdf: "PDF", pptx: "PowerPoint" };
const COLLECTIONS: Record<Collection, string> = {
  general: "一般资料",
  interview: "面试资料",
  resume: "简历",
};

const STATES: Record<Doc["status"], string> = {
  pending: "处理中",
  ready: "可用",
  failed: "失败",
};

interface Props {
  api: Api;
  library: Library;
  onAsk: () => void;
}

export function DocumentsView({ api, library, onAsk }: Props) {
  const state = useSyncExternalStore(library.subscribe, library.snapshot);
  useEffect(() => library.watch(), [library]);
  const [deleting, setDeleting] = useState<Doc | null>(null);
  const [notDeleted, setNotDeleted] = useState<string | null>(null);
  const lectures = useLectures(api);
  const news = useNews(state.documents);
  // The button that had the focus goes away with what it was for.
  const heading = useRef<HTMLHeadingElement>(null);
  const deleted = useRef(false);
  useEffect(() => {
    if (deleting || !deleted.current) return;
    deleted.current = false;
    heading.current?.focus();
  }, [deleting]);
  const { documents, loaded, more, loading, moreProblem, problem } = state;
  const pages = {
    items: documents,
    more,
    loading: loading || (!loaded && !problem),
    problem: moreProblem,
    loadMore: () => void library.loadMore(),
  };
  const remove = (doc: Doc) => {
    setNotDeleted(null);
    setDeleting(doc);
  };
  return (
    <main className="documents">
      <div className="column">
        <h1 ref={heading} tabIndex={-1}>
          文档
        </h1>
        <p>Polaris 回答问题时会在这里的文档中查找，并注明出处。</p>
        <Chooser onFiles={(files) => void library.add(files)} />
        <Uploads
          library={library}
          uploads={state.uploads}
          onCleared={() => heading.current?.focus()}
        />
        <p className="hidden" role="status">
          {news}
        </p>
        {notDeleted && (
          <p className="warning" role="alert">
            {notDeleted}
          </p>
        )}
        {problem && (
          <p className="warning" role="alert">
            {problem}
            <button type="button" onClick={library.refresh}>
              重试
            </button>
          </p>
        )}
        <ul className="cards" aria-label="文档列表">
          {documents.map((doc) => (
            <Item
              key={doc.id}
              doc={doc}
              unsure={state.unsure[doc.id]}
              lectures={lectures}
              onAsk={onAsk}
              onDelete={() => remove(doc)}
              onMove={(collection) => library.move(doc.id, collection)}
            />
          ))}
        </ul>
        {(loaded || !problem) && <PageEnd pages={pages} empty="还没有文档。" />}
      </div>
      {deleting && (
        <Delete
          library={library}
          doc={deleting}
          onClose={() => setDeleting(null)}
          onDeleted={() => {
            deleted.current = true;
          }}
          onLateProblem={setNotDeleted}
        />
      )}
    </main>
  );
}

/** Whether the server can teach a lecture. If it does not say so, nothing here offers it. */
function useLectures(api: Api): boolean {
  const [available, setAvailable] = useState(false);
  useEffect(() => {
    const request = new AbortController();
    api.hasLectures(request.signal).then(
      (found) => {
        if (!request.signal.aborted) setAvailable(found);
      },
      () => {}, // the page for lectures says what is wrong
    );
    return () => request.abort();
  }, [api]);
  return available;
}

/** For screen readers: which documents have just been processed. */
function useNews(documents: Doc[]): string {
  const [news, setNews] = useState("");
  const pending = useRef(new Set<string>());
  useEffect(() => {
    const ended = documents.filter(
      ({ id, status }) => status !== "pending" && pending.current.has(id),
    );
    pending.current = new Set(
      documents.filter(({ status }) => status === "pending").map(({ id }) => id),
    );
    if (ended.length) {
      setNews(ended.map((doc) => `${visibleName(doc.title)}：${STATES[doc.status]}`).join("；"));
    }
  }, [documents]);
  return news;
}

/** A button, and the whole window to drop files on: next to a small target, the browser would
 * leave the page and open the file. */
function Chooser({ onFiles }: { onFiles: (files: File[]) => void }) {
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const latest = useRef(onFiles);
  latest.current = onFiles;
  useEffect(() => {
    const onDrag = (event: DragEvent) => {
      if (!event.dataTransfer?.types.includes("Files")) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
      setOver(true);
    };
    const onLeave = (event: DragEvent) => {
      if (!event.relatedTarget) setOver(false); // out of the window
    };
    const onDrop = (event: DragEvent) => {
      setOver(false);
      if (!event.dataTransfer?.types.includes("Files")) return;
      event.preventDefault();
      const files = Array.from(event.dataTransfer.files);
      if (files.length) latest.current(files);
    };
    addEventListener("dragover", onDrag);
    addEventListener("dragleave", onLeave);
    addEventListener("drop", onDrop);
    return () => {
      removeEventListener("dragover", onDrag);
      removeEventListener("dragleave", onLeave);
      removeEventListener("drop", onDrop);
    };
  }, []);
  return (
    <div className={over ? "drop over" : "drop"}>
      <button type="button" className="primary" onClick={() => input.current?.click()}>
        选择文件
      </button>
      <span>或者把文件拖到这个页面</span>
      <input
        ref={input}
        type="file"
        multiple
        hidden
        accept={SUFFIXES.join(",")}
        aria-label="要上传的文件"
        onChange={(event) => {
          const files = Array.from(event.target.files ?? []);
          event.target.value = ""; // so that the same file can be chosen again
          if (files.length) onFiles(files);
        }}
      />
      <p className="hint">
        Markdown 和文本（.md、.markdown、.txt，UTF-8 编码）、PDF、PowerPoint（.pptx），每个最多{" "}
        {MAX_FILE_MB} MB。Word 等其他格式请先导出成 PDF。扫描的 PDF 要先做文字识别。
      </p>
    </div>
  );
}

const UPLOADS: Record<Upload["state"], string> = {
  waiting: "等待上传",
  sending: "上传中",
  stored: "已上传",
  failed: "没有上传",
};

interface UploadsProps {
  library: Library;
  uploads: Upload[];
  onCleared: () => void;
}

function Uploads({ library, uploads, onCleared }: UploadsProps) {
  const ended = uploads.some(({ state }) => state === "stored" || state === "failed");
  return (
    <section aria-label="这次上传">
      <ul className="uploads" aria-live="polite">
        {uploads.map(({ key, name, state, text, file }) => (
          <li key={key} aria-atomic="true" tabIndex={-1}>
            <bdi>{visibleName(name)}</bdi>{" "}
            <span className={`badge badge-${state}`}>{UPLOADS[state]}</span>
            {text && <p className={state === "failed" ? "warning" : "hint"}>{text}</p>}
            {state === "failed" && file && (
              <button
                type="button"
                aria-label={`重试：${visibleName(name)}`}
                onClick={(event) => {
                  event.currentTarget.closest("li")?.focus(); // the button goes away
                  library.retry(key);
                }}
              >
                重试
              </button>
            )}
          </li>
        ))}
      </ul>
      {ended && (
        <button
          type="button"
          onClick={() => {
            library.clearResults();
            onCleared();
          }}
        >
          清除上传结果
        </button>
      )}
    </section>
  );
}

interface ItemProps {
  doc: Doc;
  unsure: string | undefined; // why it may be old
  lectures: boolean;
  onAsk: () => void;
  onDelete: () => void;
  onMove: (collection: Collection) => Promise<string | null>;
}

function Item({ doc, unsure, lectures, onAsk, onDelete, onMove }: ItemProps) {
  const [moving, setMoving] = useState(false);
  const [notMoved, setNotMoved] = useState<string | null>(null);
  const title = visibleName(doc.title);
  const reason = unfit(doc);
  const move = async (collection: Collection) => {
    setMoving(true);
    setNotMoved(null);
    setNotMoved(await onMove(collection));
    setMoving(false);
  };
  return (
    <li>
      <p>
        <bdi>{title}</bdi>{" "}
        <span className={`badge badge-${doc.status}`}>{STATES[doc.status] ?? doc.status}</span>
      </p>
      <p className="hint">
        {FORMATS[doc.format] ?? doc.format} · {formatSize(doc.size_bytes)}
        {doc.pages !== null && ` · ${doc.pages} 页`} · {formatTime(doc.created_at)}
      </p>
      {doc.status === "pending" && (
        <p className="hint">文档一个一个处理，长的要几分钟。可以离开这个页面。</p>
      )}
      {doc.problem && <p className="warning">{explainProblem(doc.problem)}</p>}
      {doc.outdated && (
        <p className="warning">
          换过向量模型，这个文档现在只能按字词找到，不能按意思找。删除它，再重新上传，就恢复了。
        </p>
      )}
      {lectures && doc.status === "ready" && reason && (
        <p className="hint">不能当讲义学：{reason}。</p>
      )}
      {(unsure ?? notMoved) && (
        <p className="warning" role="alert">
          {unsure ?? notMoved}
        </p>
      )}
      <div className="actions">
        <label>
          用途{" "}
          <select
            aria-label={`用途：${title}`}
            value={doc.collection}
            disabled={moving}
            onChange={(event) => void move(event.target.value as Collection)}
          >
            {Object.entries(COLLECTIONS).map(([value, name]) => (
              <option key={value} value={value}>
                {name}
              </option>
            ))}
          </select>
        </label>
        {doc.status === "ready" && (
          <button type="button" aria-label={`去提问：${title}`} onClick={onAsk}>
            去提问
          </button>
        )}
        {lectures && !reason && (
          <a
            className="button"
            href={newStudyHash(doc.id)}
            aria-label={`学习这份讲义：${title}`}
          >
            学习这份讲义
          </a>
        )}
        <button type="button" aria-label={`删除：${title}`} onClick={onDelete}>
          删除
        </button>
      </div>
    </li>
  );
}

interface DeleteProps {
  library: Library;
  doc: Doc;
  onClose: () => void;
  onDeleted: () => void;
  onLateProblem: (text: string) => void; // when the dialog is closed already
}

function Delete({ library, doc, onClose, onDeleted, onLateProblem }: DeleteProps) {
  const open = useRef(true);
  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
    };
  }, []);
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const remove = async () => {
    setWorking(true);
    setProblem(null);
    try {
      await library.delete(doc.id);
      if (!open.current) return;
      onDeleted();
      onClose();
    } catch (error) {
      if (!open.current) {
        onLateProblem(`“${visibleName(doc.title)}”没有删除。${explain(error)}`);
        return;
      }
      setProblem(explain(error));
      setWorking(false);
    }
  };
  return (
    <Dialog title="删除这个文档？" onClose={onClose}>
      <blockquote>
        <bdi>{visibleName(doc.title)}</bdi>
      </blockquote>
      <ul>
        {doc.status === "pending" && <li>它还在处理，删除后就不再处理了。</li>}
        <li>Polaris 以后回答问题时不会再查到它。需要时可以重新上传。</li>
        <li>会话里已经引用过的段落会保留，点引用标记仍然能看到。</li>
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
          onClick={() => void remove()}
        >
          {working ? "正在删除…" : "删除"}
        </button>
      </footer>
    </Dialog>
  );
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}
