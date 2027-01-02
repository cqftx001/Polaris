// One open conversation. A page that shows another one makes a new Chat and disposes of this
// one, which then changes nothing any more: late events cannot get into the wrong conversation.

import { type Api, ApiError, explain, newKey, persist } from "./api";
import { type Signal, followRun } from "./follow";
import { applyEvent, hasEnded, NEW_RUN, type RunState, type Step } from "./run";
import type { OpenCall, PendingApproval, RunView, Session, StoredMessage } from "./types";

export interface Waiting {
  approvals: PendingApproval[];
  decisions: OpenCall[]; // with an unknown outcome
}

export interface Live {
  runId: string;
  question: string | null;
  run: RunState;
  waiting: Waiting | null;
  connected: boolean;
  stopping: boolean;
}

export interface Outgoing {
  text: string;
  key: string; // the same for every attempt, so the server takes the message once
  error: string | null; // null: it is being sent
}

export interface ChatState {
  session: Session | null;
  loading: boolean;
  problem: string | null; // it cannot go on without loading again
  notice: string | null;
  messages: StoredMessage[];
  live: Live | null;
  outgoing: Outgoing | null;
  // What a run that was stopped had written last. The server does not keep it as a message.
  unfinished: Record<string, Step>;
}

const EMPTY: ChatState = {
  session: null,
  loading: false,
  problem: null,
  notice: null,
  messages: [],
  live: null,
  outgoing: null,
  unfinished: {},
};

interface Hooks {
  onSession: (id: string) => void; // the first message has created it
  onChange: () => void; // something that the list of conversations shows
  onUnsent: (id: string | null, text: string) => void; // the text goes back to the input
}

export class Chat {
  state: ChatState = EMPTY;
  private listeners = new Set<() => void>();
  private life = new AbortController();
  private queue: Signal[] = [];
  private frame = 0;
  private asked = 0; // how often the server has said that the run waits

  constructor(
    private readonly api: Api,
    public id: string | null,
    private readonly hooks: Hooks,
  ) {}

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };

  snapshot = () => this.state;

  /** Loads the conversation, and follows its run if there is one. Also to try again. */
  open = async (): Promise<void> => {
    this.dispose();
    this.life = new AbortController();
    if (!this.id) return;
    const { signal } = this.life;
    this.set({ loading: true, problem: null });
    try {
      const session = await this.api.session(this.id, signal);
      const messages = await this.api.messages(this.id, 0, signal);
      if (signal.aborted) return;
      this.set({ session, messages, loading: false });
      // The messages are newer than the session: another window may have asked something since.
      const last = messages.at(-1);
      const active = last && !hasEnded(last.run_status) ? last.run_id : null;
      if (active) void this.follow(active, null);
      else this.set({ live: null });
    } catch (error) {
      if (signal.aborted) return;
      this.set({ loading: false, problem: explain(error) });
    }
  };

  /** Stops following. A message that is being sent still goes out. */
  dispose = (): void => {
    this.life.abort();
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.queue = [];
  };

  get busy(): boolean {
    const { live, outgoing, loading, problem } = this.state;
    return Boolean(live || loading || problem || (outgoing && !outgoing.error));
  }

  send = async (text: string, key = newKey()): Promise<void> => {
    if (this.busy) return;
    const { signal } = this.life;
    this.set({ outgoing: { text, key, error: null }, notice: null });
    try {
      if (!this.id) {
        // Not again by itself: each request that arrives makes another one.
        const session = await this.api.createSession();
        this.id = session.id;
        this.set({ session }, signal);
        if (!signal.aborted) this.hooks.onSession(session.id);
        this.hooks.onChange(); // it is there, also if the message does not get through
      }
      const id = this.id;
      const run = await persist(() => this.api.startRun(id, text, key));
      this.hooks.onChange();
      if (signal.aborted) return;
      this.set({ outgoing: null });
      void this.follow(run.id, text);
    } catch (error) {
      const active =
        error instanceof ApiError && error.code === "session_busy" && error.details.active_run_id;
      if (signal.aborted || active) {
        this.hooks.onUnsent(this.id, text);
        this.set({ outgoing: null }, signal);
      }
      if (signal.aborted) return;
      if (typeof active === "string") {
        await this.open(); // for the question of that run, which this page may not know
        this.set({ notice: "上一个回答还没结束，你的消息没有发出，已放回输入框。" });
      } else {
        this.set({ outgoing: { text, key, error: explain(error) } });
      }
    }
  };

  retry = (): void => {
    const { outgoing } = this.state;
    if (outgoing?.error) void this.send(outgoing.text, outgoing.key);
  };

  /** Takes a message that could not be sent back into the input. */
  takeBack = (): void => {
    const { outgoing } = this.state;
    if (!outgoing?.error) return;
    this.set({ outgoing: null });
    this.hooks.onUnsent(this.id, outgoing.text);
  };

  stop = async (): Promise<void> => {
    const { live } = this.state;
    if (!live || live.stopping) return;
    const { signal } = this.life;
    const asked = this.asked;
    this.setLive({ stopping: true });
    try {
      this.apply(await persist(() => this.api.cancel(live.runId)), asked, signal);
    } catch (error) {
      this.set({ notice: `没能停止：${explain(error)}` }, signal);
      if (!signal.aborted) this.setLive({ stopping: false });
    }
  };

  approve = (call: PendingApproval, decision: "approve" | "deny", note: string) =>
    this.answer((run) => this.api.approve(run, call.invocation_id, { decision, note }));

  decide = (call: OpenCall, decision: "succeeded" | "failed" | "retry", note: string) =>
    this.answer((run) =>
      this.api.decide(run, call.invocation_id, { decision, retries: call.retries, note }),
    );

  setSession = (session: Session): void => {
    if (session.id === this.id) this.set({ session });
  };

  dismissNotice = (): void => this.set({ notice: null });

  /** Raises what the user should know. */
  private async answer(send: (run: string) => Promise<RunView>): Promise<void> {
    const { live } = this.state;
    if (!live) return;
    const { signal } = this.life;
    const asked = this.asked;
    try {
      this.apply(await send(live.runId), asked, signal);
    } catch (error) {
      // Decided elsewhere, expired, or the answer to an earlier attempt got lost.
      if (error instanceof ApiError && error.status === 409) {
        this.apply(await this.api.run(live.runId, signal), asked, signal);
      }
      throw error;
    }
  }

  private async follow(runId: string, question: string | null): Promise<void> {
    const { signal } = this.life;
    this.set({
      live: { runId, question, run: NEW_RUN, waiting: null, connected: true, stopping: false },
    });
    if (question === null) void this.wasStopped(runId, signal);
    try {
      await followRun(
        this.api,
        runId,
        {
          onSignal: this.receive,
          onConnection: (connected) => {
            if (this.state.live?.connected !== connected) this.setLive({ connected });
          },
        },
        signal,
      );
      this.flush();
      await this.finish(runId, signal);
    } catch (error) {
      if (signal.aborted) return;
      this.flush();
      this.set({ problem: explain(error) });
    }
  }

  /** Replaces what was streamed by the stored messages, which have their citations. */
  private async finish(runId: string, signal: AbortSignal): Promise<void> {
    const id = this.id;
    if (!id) return;
    const before = this.state.messages.filter((stored) => stored.run_id !== runId);
    const after = before.at(-1)?.id ?? 0;
    const [added, session] = await persist(
      () => Promise.all([this.api.messages(id, after, signal), this.api.session(id, signal)]),
      signal,
    );
    if (signal.aborted) return;
    const last = this.state.live?.run.steps.at(-1);
    const { unfinished } = this.state;
    this.set({
      session,
      messages: [...before, ...added],
      live: null,
      unfinished: last?.text && !last.complete ? { ...unfinished, [runId]: last } : unfinished,
    });
    this.hooks.onChange();
    const next = added.at(-1); // asked in another window
    if (next && !hasEnded(next.run_status)) void this.follow(next.run_id, null);
  }

  private receive = (signal: Signal): void => {
    // At once and not with the frame: an answer that is on its way must not undo this.
    if (signal.type === "waiting") {
      this.asked += 1;
      if (signal.action === "decide") void this.look(this.life.signal);
    }
    this.queue.push(signal);
    if (!this.frame) this.frame = requestAnimationFrame(this.flush);
  };

  /** Applies everything that has come since the last frame, with one change of the page. */
  private flush = (): void => {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    const { live } = this.state;
    const queue = this.queue.splice(0);
    if (!live || !queue.length) return;
    let { run, waiting } = live;
    for (const signal of queue) {
      if (signal.type === "event") {
        run = applyEvent(run, signal.event);
        if (signal.event.payload.type === "run_status_changed") waiting = null;
      } else if (signal.type === "waiting") {
        // Said again after a reconnect. What is known about unknown outcomes stays until look().
        waiting =
          signal.action === "approve"
            ? { approvals: signal.approvals, decisions: [] }
            : { approvals: [], decisions: waiting?.decisions ?? [] };
      } else {
        run = { ...run, status: signal.status };
        waiting = null;
      }
    }
    this.setLive({ run, waiting });
  };

  /** The events do not say that somebody has asked it to stop. */
  private async wasStopped(runId: string, signal: AbortSignal): Promise<void> {
    const view = await this.api.run(runId, signal).catch(() => null);
    const same = !signal.aborted && this.state.live?.runId === runId;
    if (view?.cancel_requested && same) this.setLive({ stopping: true });
  }

  /** Asks what the run waits for. The event about an unknown outcome does not say it. */
  private async look(signal: AbortSignal): Promise<void> {
    const { live } = this.state;
    const asked = this.asked;
    if (!live) return;
    try {
      this.apply(await persist(() => this.api.run(live.runId, signal), signal), asked, signal);
    } catch (error) {
      if (!signal.aborted && this.asked === asked) this.set({ problem: explain(error) });
    }
  }

  /** `asked`: when the request was made. If the server has asked again since, that is newer. */
  private apply(view: RunView, asked: number, signal: AbortSignal): void {
    if (signal.aborted) return;
    this.flush();
    if (this.state.live?.runId !== view.id) return;
    if (view.cancel_requested) this.setLive({ stopping: true });
    if (asked !== this.asked) return;
    const { needs_approval: approvals, needs_decision: decisions } = view;
    const some = approvals.length + decisions.length > 0;
    this.setLive({ waiting: some ? { approvals, decisions } : null });
  }

  private setLive(change: Partial<Live>): void {
    if (this.state.live) this.set({ live: { ...this.state.live, ...change } });
  }

  private set(change: Partial<ChatState>, signal = this.life.signal): void {
    if (signal.aborted) return;
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) listener();
  }
}
