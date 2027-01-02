// What the API sends (src/polaris/api/schemas.py, core/events.py). Only the fields used here.

export type RunStatus =
  | "queued"
  | "running"
  | "waiting"
  | "paused"
  | "succeeded"
  | "failed"
  | "cancelled"
  | "needs_attention";

export type InvocationStatus =
  | "pending"
  | "awaiting_approval"
  | "running"
  | "waiting"
  | "succeeded"
  | "failed"
  | "denied"
  | "unknown";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type Args = { [key: string]: Json };

export interface Session {
  id: string;
  title: string | null;
  active_run_id: string | null;
  closed_at: string | null;
  last_active_at: string;
  created_at: string;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: Args;
  invalid_arguments: string | null;
}

export type Message =
  | { role: "system" | "user"; content: string }
  | { role: "assistant"; content: string; tool_calls: ToolCall[] }
  | { role: "tool"; tool_call_id: string; name: string; content: string; is_error: boolean };

export interface Citation {
  mark: string;
  status: "valid" | "gone" | "unknown";
  title: string | null;
  headings: string[];
  page: number | null;
  excerpt: string | null;
}

export interface StoredMessage {
  id: number;
  run_id: string;
  message: Message;
  created_at: string;
  run_status: RunStatus;
  run_status_reason: string | null;
  citations: Citation[];
}

export interface PendingApproval {
  invocation_id: string;
  tool_name: string;
  arguments: Args;
  reason: string;
  expires_at: string;
}

export interface OpenCall {
  invocation_id: string;
  tool_name: string;
  arguments: Args;
  message: string;
  retries: number;
}

export interface RunView {
  id: string;
  session_id: string | null;
  status: RunStatus;
  status_reason: string | null;
  cancel_requested: boolean;
  needs_decision: OpenCall[];
  needs_approval: PendingApproval[];
}

export type EventPayload =
  | { type: "run_created" }
  | { type: "run_status_changed"; to_status: RunStatus; reason: string | null }
  | { type: "text_delta"; step_no: number; text: string }
  | { type: "text_reset"; step_no: number }
  | { type: "model_response"; step_no: number; content: string; tool_calls: ToolCall[] }
  | { type: "run_continued"; step_no: number; message: string }
  | {
      type: "tool_invocation";
      invocation_id: string;
      step_no: number;
      call_index: number;
      tool_name: string;
      status: InvocationStatus;
      result: { content: string } | null;
    }
  | {
      type: "context_compacted";
      step_no: number;
      summarized_messages: number;
      cleared_results: number;
    };

export interface RunEvent {
  run_id: string;
  seq: number;
  payload: EventPayload;
}

export type FactKind = "preference" | "profile" | "weak" | "mastered";

export interface Fact {
  id: string;
  kind: FactKind;
  content: string;
  version: number;
  tainted: boolean;
  created_at: string;
  confirmed_at: string;
  pinned_at: string | null;
}

export interface DailyNoteSummary {
  day: string;
  updated_at: string;
}

export interface DailyNote extends DailyNoteSummary {
  body: string;
}

export type WorkflowStatus =
  | "running"
  | "waiting"
  | "completed"
  | "completed_with_skips"
  | "aborted"
  | "failed";

export interface WorkflowSummary {
  id: string;
  name: string;
  title: string | null;
  status: WorkflowStatus;
  reason: string | null;
  created_at: string;
  updated_at: string;
}

/** What a lecture asks (packs/study/lecture.py). */
export type Question = { about: string } & (
  | { kind: "path"; topics: { title: string; goal: string }[] }
  | {
      kind: "exercise";
      topic: string;
      explanation: string;
      feedback?: string; // on the last answer. Not in a question from before an update
      exercise: "code" | "text";
      question: string;
      starter: string;
      round: number;
      rounds: number;
    }
  | { kind: "trouble"; topic?: string; problem: string; options: string[] }
  | { kind?: undefined; action: "approve" | "decide"; run_id: string }
);

export interface Topic {
  title: string;
  goal: string;
  status: "open" | "passed" | "failed" | "skipped";
  // Once it has ended:
  reason?: string | null;
  score?: number | null;
  explanation?: string;
  question?: string | null;
  feedback?: string;
}

export interface LectureView extends WorkflowSummary {
  questions: Question[];
  progress: { title?: string; topics?: Topic[] };
}

/** The tokens of today. `held`: set aside for calls that have not ended. */
export interface Usage {
  limit: number | null; // null: none
  used: number;
  held: number;
  cost_usd: string | null; // null: the server does not know the prices
}

/** An answer to a task of a trial. `passed` is null if it says nothing about the skill. */
export interface TrialRun {
  passed: boolean | null;
  loaded: boolean;
  tokens: number;
}

export interface TrialTask {
  question: string;
  expect: string[];
  without: TrialRun | null; // null: not yet
  with_skill: TrialRun | null;
}

export interface Comparison {
  tasks: number; // only those with a grade on both sides
  without: { passed: number; tokens: number }; // tokens: of an answer, on average
  with_skill: { passed: number; tokens: number };
  loaded: number;
  verdict: "better" | "cheaper" | "same" | "costlier" | "worse" | "unknown";
}

export interface TrialSkill {
  name: string;
  version: number | null;
}

/** One version of a skill that Polaris has written. Its text never changes. */
export interface LearnedSkill {
  id: string;
  name: string;
  description: string;
  text: string;
  version: number | null; // null: never enabled
  status: "testing" | "ready" | "active" | "inactive" | "rejected" | "discarded";
  reason: string | null;
  base_id: string | null; // the version that it is to improve, and is compared with
  base_version: number | null;
  tools: string[];
  sources: { run_id: string; session_id: string | null; question: string }[];
  trial: TrialTask[];
  trial_skills: TrialSkill[]; // that both sides had as well
  trial_left_out: TrialSkill[]; // active too, but there was no room for them on either side
  comparison: Comparison | null;
  uses: {
    runs: number;
    succeeded: number;
    failed: number;
    other: number;
    tokens: number | null;
    warning: boolean;
  };
  created_at: string;
}

export interface LearnedSkills {
  learning: boolean;
  material: { usable: number; left_out: number };
  skills: LearnedSkill[]; // the newest first
}

/** A document of the user. `Document` is the page itself. */
/** What a document is for. Some searches are limited to some of them. */
export type Collection = "general" | "interview" | "resume";

export interface Doc {
  id: string;
  title: string; // the name of the file
  format: string;
  collection: Collection;
  size_bytes: number;
  status: "pending" | "ready" | "failed";
  problem: { code: string; message: string } | null;
  pages: number | null;
  chunks: number; // the passages it was cut into
  outdated: boolean;
  created_at: string;
}
