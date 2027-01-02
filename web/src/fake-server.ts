// The part of the API that a chat uses, for tests. A test pushes the events itself.

import { vi } from "vitest";
import type { EventPayload, RunStatus, RunView, Session, StoredMessage } from "./types";

export const TOKEN = "t".repeat(32);
export const uuid = (n: number) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

export const problem = (status: number, code: string, details = {}) =>
  json(status, { error: { code, message: code, details } });

interface Request {
  method: string;
  path: string;
  headers: Headers;
  body: any;
}

type Answer = Response | Error | undefined;

export class FakeServer {
  requests: Request[] = [];
  sessions = new Map<string, Session>();
  messages = new Map<string, StoredMessage[]>();
  runs = new Map<string, RunView>();
  streams: Stream[] = [];
  /** Answers first, if it wants to. An Error means that the network failed. */
  before: (request: Request, signal?: AbortSignal) => Answer | Promise<Answer> = () => undefined;
  private byKey = new Map<string, string>();
  private ids = 100;

  constructor() {
    vi.stubGlobal("fetch", this.fetch);
  }

  session(id: string, title: string | null = null): string {
    const at = "2026-12-27T10:00:00Z";
    this.sessions.set(id, {
      id,
      title,
      active_run_id: null,
      closed_at: null,
      last_active_at: at,
      created_at: at,
    });
    this.messages.set(id, []);
    return id;
  }

  run(session: string, content: string): string {
    const id = uuid(++this.ids);
    this.runs.set(id, {
      id,
      session_id: session,
      status: "running",
      status_reason: null,
      cancel_requested: false,
      needs_decision: [],
      needs_approval: [],
    });
    this.store(session, id, { role: "user", content });
    return id;
  }

  store(session: string, run_id: string, message: StoredMessage["message"]): void {
    this.messages.get(session)?.push({
      id: ++this.ids,
      run_id,
      message,
      created_at: "",
      run_status: "running",
      run_status_reason: null,
      citations: [],
    });
  }

  /** The run ends with this answer. */
  end(run_id: string, content: string, status: RunStatus = "succeeded", reason?: string): void {
    const run = this.runs.get(run_id) as RunView;
    this.store(run.session_id as string, run_id, { role: "assistant", content, tool_calls: [] });
    Object.assign(run, { status, status_reason: reason ?? null });
  }

  count = (method: string, path: RegExp) =>
    this.requests.filter((request) => request.method === method && path.test(request.path)).length;

  private fetch = async (url: string, init: RequestInit): Promise<Response> => {
    init.signal?.throwIfAborted();
    const path = url.replace(/^\/v1/, "");
    const { body: sent } = init;
    const body = sent instanceof FormData ? sent : sent ? JSON.parse(sent as string) : undefined;
    const request = {
      method: init.method ?? "GET",
      path,
      headers: new Headers(init.headers),
      body,
    };
    this.requests.push(request);
    const answer = await this.before(request, init.signal ?? undefined);
    if (answer instanceof Error) throw answer;
    if (answer) return answer;
    if (request.headers.get("Authorization") !== `Bearer ${TOKEN}`) {
      return problem(401, "unauthorized");
    }
    return this.answer(request, init.signal ?? undefined);
  };

  private answer({ method, path, headers, body }: Request, signal?: AbortSignal): Response {
    const [, kind, id = "", part = ""] = path.split(/[/?]/);
    if (kind === "sessions" && method === "POST" && !id) {
      return json(201, this.sessions.get(this.session(uuid(++this.ids))));
    }
    if (kind === "sessions" && !path.includes(id && "-")) {
      return json(200, { sessions: [...this.sessions.values()] });
    }
    if (kind === "sessions") {
      const session = this.sessions.get(id);
      if (!session) return problem(404, "not_found");
      const stored = this.messages.get(id) ?? [];
      if (part === "runs") {
        const key = headers.get("Idempotency-Key") as string;
        const run = this.byKey.get(key) ?? this.run(id, body.content);
        this.byKey.set(key, run);
        return json(202, this.runs.get(run));
      }
      if (part !== "messages") return json(200, session);
      const query = new URLSearchParams(path.split("?")[1]);
      const after = Number(query.get("after"));
      const found = stored.filter((message) => message.id > after);
      const page = found.slice(0, Number(query.get("limit"))).map((message) => {
        const run = this.runs.get(message.run_id);
        const { status = "succeeded", status_reason = null } = run ?? {};
        return { ...message, run_status: status, run_status_reason: status_reason };
      });
      return json(200, { messages: page });
    }
    const run = this.runs.get(id);
    if (kind !== "runs" || !run) return problem(404, "not_found");
    if (part === "events") {
      const stream = new Stream(id, headers.get("Last-Event-ID"), signal);
      this.streams.push(stream);
      return new Response(stream.body, { headers: { "Content-Type": "text/event-stream" } });
    }
    if (part === "cancel") run.cancel_requested = true;
    return json(part ? 202 : 200, run);
  }
}

export class Stream {
  body: ReadableStream<Uint8Array>;
  private controller!: ReadableStreamDefaultController<Uint8Array>;

  constructor(
    readonly run: string,
    readonly lastEventId: string | null,
    readonly signal?: AbortSignal,
  ) {
    this.body = new ReadableStream({ start: (controller) => void (this.controller = controller) });
    signal?.addEventListener("abort", () => this.fail(signal.reason));
    this.write(": connected\n\n");
  }

  write(text: string): void {
    this.controller.enqueue(new TextEncoder().encode(text));
  }

  event(seq: number, payload: EventPayload): void {
    const data = JSON.stringify({ run_id: this.run, seq, payload });
    this.write(`id: ${seq}\nevent: ${payload.type}\ndata: ${data}\n\n`);
  }

  say(event: string, data: unknown): void {
    this.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  }

  /** The connection breaks. */
  fail(reason: unknown = new TypeError("network error")): void {
    try {
      this.controller.error(reason);
    } catch {
      // closed already
    }
  }

  close(): void {
    this.controller.close();
  }
}
