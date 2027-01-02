// The user's documents and the files on their way to the server. Lives as long as the user is
// logged in, so that an upload goes on and keeps its result while another page is open.
//
// Several answers can be under way at once, and an old one must not undo a newer one. So each
// request notes when it was asked, and each document when the server last spoke about it.

import { type Api, ApiError, explain, PAGE, temporary } from "./api";
import type { Collection, Doc } from "./types";

export const MAX_FILE_MB = 20;
export const SUFFIXES = [".md", ".markdown", ".txt", ".pdf", ".pptx"];
const MOST = 200; // that the server gives at once
const POLL_MS = 3000;
const MAX_POLL_MS = 30_000;

export interface Upload {
  key: number;
  name: string;
  file: File | null; // as long as it may be sent
  state: "waiting" | "sending" | "stored" | "failed";
  text: string; // what came of it
  documentId: string | null;
}

export interface LibraryState {
  documents: Doc[]; // newest first, as the server sorts them
  loaded: boolean; // at least once
  more: boolean;
  loading: boolean; // more of them
  moreProblem: string | null;
  problem: string | null; // what is shown may be old
  unsure: Record<string, string>; // by document: why it alone may be old
  uploads: Upload[];
}

const EMPTY: LibraryState = {
  documents: [],
  loaded: false,
  more: false,
  loading: false,
  moreProblem: null,
  problem: null,
  unsure: {},
  uploads: [],
};

const FORMATS = "Markdown 和文本（.md、.markdown、.txt）、PDF 和 PowerPoint（.pptx）";

const PROBLEMS: Record<string, string> = {
  unsupported_format: `格式不支持，或者内容和扩展名不符。能用的是 ${FORMATS}。文本文件要用 UTF-8 编码保存。`,
  empty_file: "文件是空的。",
  encrypted: "文件有密码。请去掉密码，存一份新的再上传。",
  broken_file: "文件损坏了，或者内容和扩展名不符。请重新导出一份再上传。",
  no_text: "文件里没有文字。扫描的 PDF 要先做文字识别（OCR）再上传。",
  too_large: `文件太大：最多 ${MAX_FILE_MB} MB、1000 页、200 万个字符。可以拆成几个再上传。`,
  too_slow: "读这个文件花的时间太长。可以拆成几个，或者另外导出一份再上传。",
  embedding_refused:
    "向量服务拒绝了请求，可能是额度用完了、密钥不对，或者模型还没有下载。解决之后重新上传这个文件。",
  embedding_unavailable: "向量服务一直没有回应。等它恢复之后重新上传这个文件。",
  gave_up: "处理时中断了太多次。请重新上传这个文件。",
};

/** Why the server could not use a document, and what to do. */
export const explainProblem = ({ code, message }: { code: string; message: string }): string =>
  PROBLEMS[code] ?? (message || `处理失败（${code}）。`);

function explainUpload(error: unknown): string {
  if (!(error instanceof ApiError)) return explain(error);
  const code = error.code === "content_too_large" ? "too_large" : error.code;
  return PROBLEMS[code] ?? explain(error);
}

/**
 * Characters that turn the direction of the text or break the line, written as \uXXXX. With them a
 * file name could look like another one.
 */
export const visibleName = (name: string): string =>
  name.replace(
    /[\p{Cc}\p{Bidi_Control}\p{Zl}\p{Zp}]/gu,
    (hidden) => `\\u${hidden.charCodeAt(0).toString(16).padStart(4, "0")}`,
  );

/** What is wrong with a file for sure. Everything else is up to the server. */
export async function refusal(file: File): Promise<string | null> {
  if (file.size > MAX_FILE_MB * 1024 ** 2) {
    return `超过 ${MAX_FILE_MB} MB，没有上传。可以拆成几个再上传。`;
  }
  const name = file.name.toLowerCase();
  if (SUFFIXES.some((suffix) => name.endsWith(suffix))) return null;
  try {
    // The server knows a PDF by its content, whatever its name.
    const start = new Uint8Array(await file.slice(0, 1024).arrayBuffer());
    if (new TextDecoder("latin1").decode(start).includes("%PDF-")) return null;
  } catch {
    return "读不了它。如果这是文件夹，请选里面的文件。";
  }
  if (/\.(docx?|ppt|od[tp]|pages|key|rtf|wps|epub)$/.test(name)) {
    return "这种格式不支持。请先导出成 PDF 再上传。";
  }
  return `这种格式不支持。能用的是 ${FORMATS}。`;
}

/** As the server sorts them. */
const order = (a: Doc, b: Doc): number =>
  Date.parse(b.created_at) - Date.parse(a.created_at) ||
  compare(b.created_at, a.created_at) || // it is more exact than a Date
  compare(a.id, b.id);
const compare = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);

export class Library {
  state: LibraryState = EMPTY;
  private listeners = new Set<() => void>();
  private life = new AbortController();
  private clock = 0;
  private heard = new Map<string, number>(); // by document: when the server last spoke about it
  private gone = new Set<string>(); // an id never comes back
  private doubted = new Set<string>(); // nothing was read since something changed it
  // From the newest document of the last look down to this one, nothing is missing.
  private top: Doc | null = null;
  private end: Doc | null = null;
  private keys = 0;
  private sending = false;
  private watching: AbortController | null = null;
  private asking = false;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private failures = 0;

  constructor(private readonly api: Api) {}

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };

  snapshot = () => this.state;

  /** Whether a file has not arrived yet. */
  uploading = () => this.state.uploads.some(({ state }) => state === "waiting" || state === "sending");

  open = (): void => addEventListener("beforeunload", this.warn);

  /** Whatever is under way comes to nothing. */
  close = (): void => {
    this.life.abort();
    this.life = new AbortController(); // React may open it again
    this.pause();
    removeEventListener("beforeunload", this.warn);
  };

  private warn = (event: BeforeUnloadEvent): void => {
    if (this.uploading()) event.preventDefault(); // the browser asks
  };

  // --- the list ---

  /** Keeps the list up to date while the page can be seen. Returns how to stop. */
  watch = (): (() => void) => {
    const update = () => {
      this.pause();
      if (!document.hidden) {
        this.watching = new AbortController();
        void this.ask();
      }
    };
    document.addEventListener("visibilitychange", update);
    update();
    return () => {
      document.removeEventListener("visibilitychange", update);
      this.pause();
    };
  };

  /** Asks now, and not only after the pause that follows an error. */
  refresh = (): void => {
    this.failures = 0;
    void this.ask();
  };

  private pause(): void {
    this.watching?.abort();
    this.watching = null;
    this.asking = false;
    this.failures = 0;
    this.unplan();
  }

  private unplan(): void {
    clearTimeout(this.timer);
    this.timer = undefined;
  }

  private async ask(): Promise<void> {
    if (!this.watching || this.asking) return;
    this.unplan();
    this.asking = true;
    const { signal } = this.watching;
    let again = true;
    try {
      await this.look(signal);
      this.failures = 0;
      if (!signal.aborted) this.set({ problem: null });
    } catch (error) {
      if (signal.aborted) return;
      this.failures += 1;
      again = temporary(error);
      this.set({ problem: explain(error) });
    }
    if (signal.aborted) return; // another one may ask by now
    this.asking = false;
    if (again) this.plan();
  }

  /** The next look: while something is being processed, or after an error. One that is planned
   * already stays, or many uploads in a row would put it off until the last one. */
  private plan(): void {
    if (!this.watching || this.asking || this.timer !== undefined) return;
    if (!this.unsettled().length && !this.failures) return;
    const delay = Math.min(MAX_POLL_MS, POLL_MS * 2 ** this.failures);
    this.timer = setTimeout(() => void this.ask(), delay);
  }

  /** To be read again. */
  private unsettled(): string[] {
    const pending = this.state.documents.filter(({ status }) => status === "pending");
    return [...new Set([...pending.map(({ id }) => id), ...Object.keys(this.state.unsure)])];
  }

  private async look(signal: AbortSignal): Promise<void> {
    const asked = ++this.clock;
    const limit = Math.min(MOST, Math.max(PAGE, this.state.documents.length));
    const page = await this.api.documents(limit, 0, signal);
    if (signal.aborted) return;
    const last = page.length < limit ? null : (page.at(-1) as Doc);
    const found = new Set(page.map(({ id }) => id));
    // One that should be there and is not was deleted in another window.
    for (const doc of this.state.documents) {
      if (found.has(doc.id) || this.newer(doc.id, asked)) continue;
      if (!last || order(doc, last) < 0) this.forget(doc.id);
    }
    // So many are new that some between them and the known ones are not on this page.
    const gap = last && this.state.loaded && (!this.top || order(last, this.top) < 0);
    this.top = page[0] ?? null;
    if (gap) this.drop((doc) => order(doc, last) > 0); // they come again with the next pages
    this.merge(page, asked);
    if (!last) this.set({ loaded: true, more: false });
    else if (gap) {
      this.end = last;
      this.set({ more: true });
    } else if (!this.end || order(this.end, last) < 0) {
      // If all were loaded before, they still are: new ones come first.
      const more = this.state.more || !this.state.loaded;
      this.end = last;
      this.set({ loaded: true, more });
    }
    // An old document that was uploaded again can be further down than that.
    for (const id of this.unsettled()) {
      if (found.has(id) || this.newer(id, asked)) continue;
      const since = ++this.clock;
      try {
        this.merge([await this.api.document(id, signal)], since);
      } catch (error) {
        if (!(error instanceof ApiError && error.status === 404)) throw error;
        if (!signal.aborted) this.forget(id);
      }
    }
  }

  loadMore = async (): Promise<void> => {
    if (this.state.loading || !this.end) return;
    const { signal } = this.life;
    this.set({ loading: true, moreProblem: null });
    try {
      const end = this.end;
      // Begins with the last known one, to see that nothing is missing in between: others may
      // have come or gone since, also in another window.
      let offset = this.state.documents.filter((doc) => order(doc, end) <= 0).length - 1;
      let back = 1; // mostly only a few are gone
      let page: Doc[];
      let asked: number;
      for (;;) {
        offset = Math.max(0, offset);
        asked = ++this.clock;
        page = await this.api.documents(PAGE, offset, signal);
        if (signal.aborted) return;
        const [first, last] = [page[0], page.at(-1)];
        if (offset > 0 && (!first || order(first, this.end) > 0)) {
          offset -= back;
          back = Math.min(PAGE - 1, back * 4);
        } else if (last && page.length === PAGE && order(last, this.end) <= 0) offset += PAGE - 1;
        else break;
      }
      this.merge(page, asked);
      const last = page.at(-1);
      if (last && order(this.end, last) < 0) this.end = last;
      this.set({ loading: false, more: page.length === PAGE });
      this.plan();
    } catch (error) {
      if (!signal.aborted) this.set({ loading: false, moreProblem: explain(error) });
    }
  };

  /** Returns what the user should know. What is shown afterwards is what the server has now: its
   * answer can be old when it arrives, and a move can have worked although the answer is lost. */
  move = async (id: string, collection: Collection): Promise<string | null> => {
    const { signal } = this.life;
    let problem: unknown = null;
    try {
      await this.api.moveDocument(id, collection);
    } catch (error) {
      problem = error;
    }
    const unsure =
      problem === null
        ? "用途改好了，但没能读到最新的状态，这里显示的可能是旧的。"
        : `不确定用途有没有改成：${explain(problem)}这里显示的可能是旧的。`;
    const now = await this.reread(id, unsure, signal);
    if (problem === null || id in this.state.unsure || now?.collection === collection) return null;
    return `用途没有改成：${explain(problem)}`;
  };

  /** Reads a document that has changed. Until an answer comes that was asked for after this, older
   * ones do not count; if it cannot be read now, ``unsure`` is shown and ``look`` goes on. */
  private async reread(id: string, unsure: string, signal: AbortSignal): Promise<Doc | null> {
    this.heard.set(id, ++this.clock);
    this.doubted.add(id);
    const asked = ++this.clock;
    try {
      const doc = await this.api.document(id, signal);
      if (signal.aborted || this.gone.has(id)) return null;
      this.merge([doc], asked);
      this.plan();
      return this.state.documents.find((one) => one.id === id) ?? doc; // others may know more
    } catch (error) {
      if (signal.aborted || this.gone.has(id)) return null;
      if (error instanceof ApiError && error.status === 404) {
        this.forget(id);
        return null;
      }
      if (this.doubted.has(id)) {
        this.set({ unsure: { ...this.state.unsure, [id]: unsure } });
        this.plan();
      }
      return this.state.documents.find((doc) => doc.id === id) ?? null;
    }
  }

  private forget(id: string): void {
    this.gone.add(id);
    this.drop((doc) => doc.id === id);
    this.settled([id]);
  }

  private settled(ids: string[]): void {
    for (const id of ids) this.doubted.delete(id);
    if (!ids.some((id) => id in this.state.unsure)) return;
    const left = Object.entries(this.state.unsure).filter(([id]) => !ids.includes(id));
    this.set({ unsure: Object.fromEntries(left) });
  }

  /** Raises what the user should know. */
  delete = async (id: string): Promise<void> => {
    try {
      await this.api.deleteDocument(id);
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) throw error;
    }
    this.forget(id);
    this.set({ uploads: this.state.uploads.filter((upload) => upload.documentId !== id) });
  };

  private newer = (id: string, asked: number) => (this.heard.get(id) ?? 0) > asked;

  private merge(found: Doc[], asked: number): void {
    const news = found.filter(({ id }) => !this.gone.has(id) && !this.newer(id, asked));
    if (!news.length) return;
    const now = ++this.clock;
    for (const { id } of news) this.heard.set(id, now);
    const ids = new Set(news.map(({ id }) => id));
    const others = this.state.documents.filter(({ id }) => !ids.has(id));
    this.set({ documents: [...others, ...news].sort(order) });
    this.settled([...ids]);
  }

  private drop(which: (doc: Doc) => boolean): void {
    const left = this.state.documents.filter((doc) => !which(doc));
    if (left.length < this.state.documents.length) this.set({ documents: left });
  }

  // --- uploads ---

  add = async (files: File[]): Promise<void> => {
    const { signal } = this.life;
    const uploads = await Promise.all(
      files.map(async (file): Promise<Upload> => {
        const text = await refusal(file);
        return {
          key: ++this.keys,
          name: file.name,
          file: text === null ? file : null,
          state: text === null ? "waiting" : "failed",
          text: text ?? "",
          documentId: null,
        };
      }),
    );
    this.set({ uploads: [...this.state.uploads, ...uploads] }, signal);
    void this.send();
  };

  /** Harmless if the file has arrived after all: the server stores the same file once. */
  retry = (key: number): void => {
    this.change(key, { state: "waiting", text: "" });
    void this.send();
  };

  clearResults = (): void => {
    const open = this.state.uploads.filter(
      ({ state }) => state === "waiting" || state === "sending",
    );
    this.set({ uploads: open });
  };

  /** One after the other, as the server takes them. */
  private async send(): Promise<void> {
    const { signal } = this.life;
    if (this.sending) return;
    this.sending = true;
    try {
      for (;;) {
        const next = this.state.uploads.find(({ state }) => state === "waiting");
        if (!next?.file || signal.aborted) return;
        await this.sendOne(next.key, next.file, signal);
      }
    } finally {
      this.sending = false;
    }
  }

  private async sendOne(key: number, file: File, signal: AbortSignal): Promise<void> {
    this.change(key, { state: "sending" });
    const asked = ++this.clock;
    try {
      const { doc, known } = await this.api.upload(file, signal);
      if (signal.aborted) return;
      // It may have started a document again that others saw fail, or be older than a move.
      if (this.newer(doc.id, asked) && !this.gone.has(doc.id)) {
        await this.reread(doc.id, "没能读到最新的状态，这里显示的可能是旧的。", signal);
        if (signal.aborted) return;
      } else this.merge([doc], this.clock);
      if (this.gone.has(doc.id)) {
        // It was there already, and the user has deleted it meanwhile.
        this.set({ uploads: this.state.uploads.filter((upload) => upload.key !== key) });
        return;
      }
      this.change(key, {
        state: "stored",
        file: null,
        documentId: doc.id,
        text: explainStored(doc, known, file.name),
      });
      this.plan();
    } catch (error) {
      if (signal.aborted) return;
      const readable = await file.slice(0, 1).arrayBuffer().then(
        () => true,
        () => false,
      );
      const again = readable && (!(error instanceof ApiError) || temporary(error));
      this.change(key, {
        state: "failed",
        file: again ? file : null,
        text: readable
          ? explainUpload(error)
          : "读不了这个文件，它可能改过、移走了，或者是文件夹。请重新选择。",
      });
    }
  }

  private change(key: number, change: Partial<Upload>): void {
    this.set({
      uploads: this.state.uploads.map((old) => (old.key === key ? { ...old, ...change } : old)),
    });
  }

  private set(change: Partial<LibraryState>, signal = this.life.signal): void {
    if (signal.aborted) return;
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) listener();
  }
}

function explainStored(doc: Doc, known: boolean, name: string): string {
  // The server keeps the first name of a file. It cuts a long one.
  const other = name.startsWith(doc.title) ? "" : `，列表里叫“${visibleName(doc.title)}”`;
  if (!known) {
    return other
      ? `同一个文件已经在处理${other}，不会重复保存。`
      : "开始处理，进度看下面的列表。";
  }
  return doc.outdated
    ? `同一个文件以前传过${other}，但换过向量模型。请先删除它，再重新上传。`
    : `同一个文件以前传过${other}，已经可以用，没有重复处理。`;
}
