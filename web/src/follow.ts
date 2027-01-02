import { type Api, sleep, temporary } from "./api";
import { type SseEvent, SseParser } from "./sse";
import type { LectureView, PendingApproval, RunEvent, RunStatus } from "./types";

// The server sends a heartbeat every 15 seconds. After a sleep of the computer a connection can
// look open for ever.
const SILENCE_MS = 45_000;
const MAX_DELAY_MS = 15_000;

export type Signal =
  | { type: "event"; event: RunEvent }
  | { type: "waiting"; action: "approve"; approvals: PendingApproval[] }
  | { type: "waiting"; action: "decide" }
  | { type: "end"; status: RunStatus };

interface Handlers {
  onSignal: (signal: Signal) => void;
  onConnection: (connected: boolean) => void;
}

/**
 * Passes on the run's events from the first one, until it has ended. Goes on after the last event
 * when the connection has been broken.
 */
export async function followRun(
  api: Api,
  runId: string,
  { onSignal, onConnection }: Handlers,
  signal: AbortSignal,
): Promise<void> {
  let last = 0;
  await followStream(
    api,
    `/runs/${runId}/events`,
    {
      headers: (): Record<string, string> => (last ? { "Last-Event-ID": String(last) } : {}),
      onEvent: (received) => {
        const parsed = parse(received);
        if (!parsed) return false;
        onSignal(parsed);
        if (parsed.type === "event") last = parsed.event.seq;
        return parsed.type === "end";
      },
      onConnection,
    },
    signal,
  );
}

/** Passes on the whole state of a lecture, now and after each change, until it has ended. */
export async function followLecture(
  api: Api,
  id: string,
  onView: (view: LectureView) => void,
  onConnection: (connected: boolean) => void,
  signal: AbortSignal,
): Promise<void> {
  const onEvent = ({ event, data }: SseEvent) => {
    if (event === "state") onView(JSON.parse(data));
    return event === "end";
  };
  const headers = () => ({});
  await followStream(api, `/workflows/${id}/events`, { headers, onEvent, onConnection }, signal);
}

interface StreamHandlers {
  headers: () => Record<string, string>;
  onEvent: (event: SseEvent) => boolean; // whether it was the last one
  onConnection: (connected: boolean) => void;
}

/**
 * Connects again when the connection breaks. Raises what does not get better by trying again, and
 * when `signal` is aborted.
 */
async function followStream(
  api: Api,
  path: string,
  { headers, onEvent, onConnection }: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  let failures = 0;
  for (;;) {
    const attempt = new AbortController();
    const stop = () => attempt.abort(signal.reason);
    signal.throwIfAborted();
    signal.addEventListener("abort", stop, { once: true });
    let watchdog = setTimeout(stop, SILENCE_MS);
    try {
      const response = await api.fetch("GET", path, {
        headers: headers(),
        signal: attempt.signal,
      });
      if (response.status === 204 || !response.body) return;
      onConnection(true);
      const reader = response.body.getReader();
      const parser = new SseParser();
      for (;;) {
        const { done, value } = await reader.read();
        signal.throwIfAborted();
        if (done) break; // e.g. the server restarts
        clearTimeout(watchdog);
        watchdog = setTimeout(stop, SILENCE_MS);
        for (const received of parser.push(value)) {
          failures = 0;
          if (onEvent(received)) return;
        }
      }
    } catch (error) {
      signal.throwIfAborted();
      if (!attempt.signal.aborted && !temporary(error)) throw error;
    } finally {
      clearTimeout(watchdog);
      signal.removeEventListener("abort", stop);
      attempt.abort(); // also lets go of a stream that is not read to its end
    }
    onConnection(false);
    const delay = Math.min(MAX_DELAY_MS, 500 * 2 ** failures++);
    await sleep(delay * (0.75 + Math.random() / 2), signal);
  }
}

function parse({ id, event, data }: SseEvent): Signal | null {
  const body = JSON.parse(data);
  if (id !== null) return { type: "event", event: body };
  if (event === "end") return { type: "end", status: body.status };
  if (event !== "waiting") return null;
  return body.action === "approve"
    ? { type: "waiting", action: "approve", approvals: body.approvals }
    : { type: "waiting", action: "decide" };
}
