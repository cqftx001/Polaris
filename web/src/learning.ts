// The words for what a lecture (packs/study/lecture.py) is doing, and why something went wrong.

import { explainEnd } from "./run";
import type { Doc, LectureView, Question, Topic, WorkflowStatus } from "./types";

export const MAX_WISH_CHARS = 1000; // also of a wish for another path
export const MAX_ANSWER_CHARS = 8000;
const MAX_CHUNKS = 400; // of a document

/** Why a document cannot be a lecture, or null. The server has the last word. */
export function unfit({ status, chunks }: Doc): string | null {
  if (status === "pending") return "还在处理";
  if (status !== "ready") return "处理失败";
  if (!chunks) return "没有内容";
  return chunks > MAX_CHUNKS ? `太长，超过 ${MAX_CHUNKS} 段` : null;
}

export const STATUS: Record<WorkflowStatus, string> = {
  running: "进行中",
  waiting: "等你作答",
  completed: "已学完",
  completed_with_skips: "学完，有跳过",
  aborted: "已结束",
  failed: "失败",
};

export const over = (status: WorkflowStatus) => status !== "running" && status !== "waiting";

const REASONS: Record<string, string> = {
  cancelled: "你结束了这次学习。",
  stopped: "模型没有回应，你选择了停止。",
  budget_exhausted: "用完了一次学习的模型用量上限，提前结束了。可以把文档拆小一些再学。",
  no_usable_path: "模型几次都没有给出能用的学习路径。可以再试一次，或者换一个模型。",
  document_deleted: "这份文档已经删除，不能继续了。",
  unknown_workflow: "这个服务器不再提供讲义学习。",
  internal_error: "服务器连续出错，已放弃。",
};

export function explainOver({ status, reason }: Pick<LectureView, "status" | "reason">): string {
  if (status === "completed") return "全部学完了。";
  if (status === "completed_with_skips") return "学完了，有的知识点跳过了，原因见下面。";
  return REASONS[reason ?? ""] ?? `提前结束了${reason ? `（${reason}）` : ""}。`;
}

const SKIPPED: Record<string, string> = {
  NO_EXERCISE: "模型几次都没有出好练习。",
  QUIZ_UNVERIFIED: "模型出的代码题几次都通不过自己的测试，所以没有拿来考你。",
  NOT_GRADED: "你的回答没有判分：沙箱用不了，或者模型没有给出能用的结果。",
  NOT_RECORDED:
    "成绩没有记进复习计划：可能是你拒绝了，没有配置学习记录服务，或者你设的规则不允许。",
};

export const explainSkipped = (reason: string | null | undefined): string =>
  SKIPPED[reason ?? ""] ?? `跳过了${reason ? `（${reason}）` : ""}。`;

/** A question of the kind "trouble": what went wrong. */
export function explainTrouble({ about, problem }: { about: string; problem: string }): string {
  if (about.startsWith("sandbox:")) return "运行代码的沙箱现在用不了，没法检查你的答案。";
  if (about.startsWith("record:")) return `成绩没能记进复习计划：学习记录服务出错了（${problem}）。`;
  if (about.startsWith("quota:")) {
    return "今天的 token 额度用完了。进度都保存着，零点后点“再试一次”就能接着学。";
  }
  if (problem === "context_overflow") return "这一步的内容太长，模型放不下。";
  return (explainEnd("failed", problem) ?? "模型没有回应。").replaceAll("回答", "这一步");
}

export const OPTIONS: Record<string, string> = {
  retry: "再试一次",
  skip: "跳过这个知识点",
  stop: "停止学习",
};

// What a model could not do for one topic has only its number, in what it is about.
const NUMBER = /^(?:failed|quota):(?:explain|quiz|grade|review):(\d+)/;

export function topicOf(question: Question, topics: Topic[]): Topic | undefined {
  const number = NUMBER.exec(question.about)?.[1];
  if (number !== undefined) return topics[Number(number)];
  return "topic" in question ? topics.find(({ title }) => title === question.topic) : undefined;
}

const TOPICS: Record<string, string> = { passed: "通过", failed: "没通过", skipped: "跳过" };

/** `open`: the lecture goes on. */
export function badge(topic: Topic, question: Question | undefined, open: boolean): string {
  if (topic.status !== "open") return TOPICS[topic.status] ?? topic.status;
  if (!open) return "没学完";
  if (!question) return "处理中";
  return question.kind === "exercise" ? "等你作答" : "等你决定";
}

export const percent = (score: number): string => `${Math.round(score * 100)} 分`;
