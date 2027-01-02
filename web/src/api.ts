import type {
  DailyNote,
  DailyNoteSummary,
  Collection,
  Doc,
  Fact,
  FactKind,
  Json,
  LearnedSkill,
  LearnedSkills,
  LectureView,
  RunView,
  Session,
  StoredMessage,
  Usage,
  WorkflowSummary,
} from "./types";

export const PAGE = 50;
const MESSAGES_PAGE = 200;
export const MAX_MESSAGE_CHARS = 32_000;
const ATTEMPTS = 4;

/** The server has answered, with an error. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly details: Record<string, unknown> = {},
  ) {
    super(message);
  }
}

const EXPLAINED: Record<string, string> = {
  unauthorized: "访问令牌无效。",
  not_found: "没有找到，可能已经删除。",
  session_busy: "这个会话还有回答没结束。先等它结束或停止它。",
  conflict: "它已经处理过了，或者现在不能这样操作。",
  invalid_request: "请求的内容不符合要求。",
  content_too_large: "内容太长。",
  database_unavailable: "数据库没有回应，请稍后再试。",
  worker_stopped: "服务器已经停止处理回答，需要重新启动。",
  name_taken: "服务器自带的 skill 里已经有这个名字，所以不能启用。",
  too_many_skills: "启用的 skill 太多了，目录放不下。先停用一个。",
  fact_changed: "这条事实刚刚变过了。",
  too_much_pinned: "置顶的内容太多了（最多 8 条，总共约 650 个 token）。先取消或缩短一条。",
  documents_unavailable:
    "这个服务器没有配置向量模型，不能接收文档。请按 .env.example 里 POLARIS_EMBEDDING_PROVIDER 的说明配置，然后重新启动。",
};

export function explain(error: unknown): string {
  if (error instanceof ApiError) {
    return EXPLAINED[error.code] ?? `服务器出错（${error.status} ${error.code}）。`;
  }
  return error instanceof TypeError ? "连不上 Polaris 服务器。" : "出了意外的错误。";
}

/** Whether the same request may succeed later: no answer, or one that says "not now". */
export function temporary(error: unknown): boolean {
  if (error instanceof ApiError) return error.status >= 500 || error.status === 429;
  return error instanceof TypeError; // what fetch throws if the network fails
}

interface Options {
  body?: unknown; // sent as JSON, except a FormData
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

export class Api {
  constructor(
    private readonly token: string,
    private readonly onUnauthorized: () => void = () => {},
  ) {}

  /** Raises ApiError for every answer that is not a success. */
  async fetch(method: string, path: string, options: Options = {}): Promise<Response> {
    const headers: Record<string, string> = {
      ...options.headers,
      Authorization: `Bearer ${this.token}`,
    };
    const { body } = options;
    // The browser writes the type of a form itself, with the boundary between its parts.
    const form = body instanceof FormData;
    if (body !== undefined && !form) headers["Content-Type"] = "application/json";
    const response = await fetch(`/v1${path}`, {
      method,
      headers,
      body: form || body === undefined ? body : JSON.stringify(body),
      signal: options.signal,
      cache: "no-store",
      credentials: "omit",
    });
    if (response.ok) return response;
    const error = await response
      .json()
      .then((body) => body?.error)
      .catch(() => null);
    if (response.status === 401) this.onUnauthorized();
    throw new ApiError(
      response.status,
      String(error?.code ?? "unexpected"),
      String(error?.message ?? ""),
      error?.details,
    );
  }

  private async json<T>(method: string, path: string, options?: Options): Promise<T> {
    return (await this.fetch(method, path, options)).json() as Promise<T>;
  }

  sessions = async (limit: number, offset = 0, signal?: AbortSignal): Promise<Session[]> => {
    const path = `/sessions?limit=${limit}&offset=${offset}`;
    return (await this.json<{ sessions: Session[] }>("GET", path, { signal })).sessions;
  };

  createSession = (): Promise<Session> => this.json("POST", "/sessions", { body: {} });

  session = (id: string, signal?: AbortSignal): Promise<Session> =>
    this.json("GET", `/sessions/${id}`, { signal });

  usage = (signal?: AbortSignal): Promise<Usage> => this.json("GET", "/usage", { signal });

  closeSession = (id: string): Promise<Session> => this.json("POST", `/sessions/${id}/close`);

  /** All messages after that one. */
  messages = async (id: string, after: number, signal?: AbortSignal): Promise<StoredMessage[]> => {
    const all: StoredMessage[] = [];
    for (;;) {
      const path = `/sessions/${id}/messages?after=${after}&limit=${MESSAGES_PAGE}`;
      const page = await this.json<{ messages: StoredMessage[] }>("GET", path, { signal });
      all.push(...page.messages);
      const last = page.messages.at(-1);
      if (!last || page.messages.length < MESSAGES_PAGE) return all;
      after = last.id;
    }
  };

  startRun = (session: string, content: string, key: string): Promise<RunView> =>
    this.json("POST", `/sessions/${session}/runs`, {
      body: { content },
      headers: { "Idempotency-Key": key },
    });

  run = (id: string, signal?: AbortSignal): Promise<RunView> =>
    this.json("GET", `/runs/${id}`, { signal });

  cancel = (id: string): Promise<RunView> => this.json("POST", `/runs/${id}/cancel`);

  approve = (
    run: string,
    invocation: string,
    body: { decision: "approve" | "deny"; note: string },
  ): Promise<RunView> =>
    this.json("POST", `/runs/${run}/invocations/${invocation}/approval`, { body });

  decide = (
    run: string,
    invocation: string,
    body: { decision: "succeeded" | "failed" | "retry"; retries: number; note: string },
  ): Promise<RunView> =>
    this.json("POST", `/runs/${run}/invocations/${invocation}/decision`, { body });

  facts = async (
    only: FactKind | "pinned" | null,
    offset: number,
    signal?: AbortSignal,
  ): Promise<Fact[]> => {
    const filter = only === "pinned" ? "&pinned=true" : only ? `&kind=${only}` : "";
    const path = `/facts?limit=${PAGE}&offset=${offset}${filter}`;
    return (await this.json<{ facts: Fact[] }>("GET", path, { signal })).facts;
  };

  confirmFact = (id: string): Promise<Fact> => this.json("POST", `/facts/${id}/confirm`);

  addFact = (content: string, kind: FactKind): Promise<Fact> =>
    this.json("POST", "/facts", { body: { content, kind } });

  /** An id stands for one version. If it is not the latest, the error has that one as `current`. */
  editFact = (id: string, content: string, kind: FactKind): Promise<Fact> =>
    this.json("PATCH", `/facts/${id}`, { body: { content, kind } });

  pinFact = (id: string, pinned: boolean): Promise<Fact> =>
    this.json(pinned ? "PUT" : "DELETE", `/facts/${id}/pin`);

  forgetFact = async (id: string): Promise<void> => {
    await this.fetch("DELETE", `/facts/${id}`);
  };

  learnedSkills = (signal?: AbortSignal): Promise<LearnedSkills> =>
    this.json("GET", "/skills/learned", { signal });

  decideSkill = (
    id: string,
    decision: "enable" | "reject" | "disable",
  ): Promise<LearnedSkill> =>
    this.json("POST", `/skills/learned/${id}/decision`, { body: { decision } });

  documents = async (limit: number, offset: number, signal?: AbortSignal): Promise<Doc[]> => {
    const path = `/documents?limit=${limit}&offset=${offset}`;
    return (await this.json<{ documents: Doc[] }>("GET", path, { signal })).documents;
  };

  document = (id: string, signal?: AbortSignal): Promise<Doc> =>
    this.json("GET", `/documents/${id}`, { signal });

  /** `known`: the same file was there already, and ready. */
  upload = async (file: File, signal?: AbortSignal): Promise<{ doc: Doc; known: boolean }> => {
    const body = new FormData();
    body.append("file", file);
    const response = await this.fetch("POST", "/documents", { body, signal });
    return { doc: (await response.json()) as Doc, known: response.status === 200 };
  };

  moveDocument = (id: string, collection: Collection): Promise<Doc> =>
    this.json("PATCH", `/documents/${id}`, { body: { collection } });

  deleteDocument = async (id: string): Promise<void> => {
    await this.fetch("DELETE", `/documents/${id}`);
  };

  /** `available`: the names of the workflows that this server can start. */
  lectures = (
    offset: number,
    signal?: AbortSignal,
  ): Promise<{ available: string[]; workflows: WorkflowSummary[] }> =>
    this.json("GET", `/workflows?name=lecture&limit=${PAGE}&offset=${offset}`, { signal });

  documentPage = (offset: number, signal?: AbortSignal): Promise<Doc[]> =>
    this.documents(PAGE, offset, signal);

  /** Whether this server can start a lecture. */
  hasLectures = async (signal?: AbortSignal): Promise<boolean> => {
    const path = "/workflows?name=lecture&limit=1";
    const { available } = await this.json<{ available: string[] }>("GET", path, { signal });
    return available.includes("lecture");
  };

  startLecture = (document_id: string, wish: string, key: string): Promise<LectureView> =>
    this.json("POST", "/workflows", {
      body: { name: "lecture", input: { document_id, wish } },
      headers: { "Idempotency-Key": key },
    });

  /** The first answer to a question counts. Sending the same one again is harmless. */
  answerLecture = async (id: string, about: string, answer: Json): Promise<void> => {
    await this.fetch("POST", `/workflows/${id}/answers`, { body: { about, answer } });
  };

  cancelLecture = async (id: string): Promise<void> => {
    await this.fetch("POST", `/workflows/${id}/cancel`);
  };

  dailyNotes = async (offset: number, signal?: AbortSignal): Promise<DailyNoteSummary[]> => {
    const path = `/daily-notes?limit=${PAGE}&offset=${offset}`;
    return (await this.json<{ notes: DailyNoteSummary[] }>("GET", path, { signal })).notes;
  };

  dailyNote = (day: string, signal?: AbortSignal): Promise<DailyNote> =>
    this.json("GET", `/daily-notes/${day}`, { signal });
}

/** crypto.randomUUID is missing on pages that did not come over HTTPS or from this computer. */
export function newKey(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const stop = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", stop);
      resolve();
    }, ms);
    if (signal?.aborted) stop();
    else signal?.addEventListener("abort", stop, { once: true });
  });
}

/** Tries again a few times if the network or the server is away for a moment. */
export async function persist<T>(request: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await request();
    } catch (error) {
      if (signal?.aborted || attempt === ATTEMPTS || !temporary(error)) throw error;
      await sleep(400 * 2 ** (attempt - 1), signal);
    }
  }
}
