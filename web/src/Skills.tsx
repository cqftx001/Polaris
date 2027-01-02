import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { type Api, explain } from "./api";
import { Dialog } from "./Dialog";
import { hashOf } from "./route";
import type { Comparison, LearnedSkill, LearnedSkills, TrialRun, TrialSkill, TrialTask } from "./types";

const POLL_MS = 10_000;

const VERDICTS: Record<Comparison["verdict"], string> = {
  better: "做对的更多。",
  cheaper: "做对的一样多，token 更少。",
  same: "看不出区别。",
  costlier: "做对的一样多，但 token 更多。不太值得启用。",
  worse: "做对的更少。不建议启用。",
  unknown: "没有一道题两边都判了分，所以比不出来。",
};

const REASONS: Record<string, string> = {
  few_examples: "这些对话里重复的做法不够多",
  duplicate: "和已有的 skill 重复，或者和你不要的那个太像",
  tools: "写到了这些对话里没用过的工具",
  no_tasks: "模型没有写出能用的测试题",
  tokens: "连续 3 天，当天可用的 token 都不够让试跑再往前走一步",
  no_room: "skill 列表放不下它，没法公平地试跑",
};

type Decision = "enable" | "reject" | "disable";

export function SkillsView({ api }: { api: Api }) {
  const [found, setFound] = useState<LearnedSkills | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [working, setWorking] = useState(false);
  const [rejecting, setRejecting] = useState<LearnedSkill | null>(null);
  const request = useRef(new AbortController());

  const load = useCallback(async () => {
    request.current.abort(); // so that an old answer cannot replace a newer one
    const { signal } = (request.current = new AbortController());
    try {
      const now = await api.learnedSkills(signal);
      if (signal.aborted) return;
      setFound(now);
      setProblem(null);
    } catch (error) {
      if (!signal.aborted) setProblem(explain(error));
    }
  }, [api]);
  useEffect(() => {
    void load();
    // Drafts come and go in the background.
    const timer = setInterval(() => !document.hidden && void load(), POLL_MS);
    return () => {
      clearInterval(timer);
      request.current.abort();
    };
  }, [load]);

  const decide = async (skill: LearnedSkill, decision: Decision) => {
    setWorking(true);
    setMessage(null);
    try {
      const { name, version } = await api.decideSkill(skill.id, decision);
      setMessage(
        decision === "enable"
          ? `已启用 ${name} 第 ${version} 版，从下一条消息开始生效。`
          : decision === "disable"
            ? `已停用 ${name}，从下一条消息开始不再使用。`
            : `不要 ${name} 了，以后也不会再提类似的。`,
      );
    } catch (error) {
      setMessage(explain(error));
    }
    await load(); // others may have changed with it, or before it
    setWorking(false);
  };

  const skills = found?.skills ?? [];
  const of = (...statuses: LearnedSkill["status"][]) =>
    skills.filter((skill) => statuses.includes(skill.status));
  const button = (skill: LearnedSkill, decision: Decision, label: string, primary = false) => (
    <button
      type="button"
      className={primary ? "primary" : undefined}
      aria-label={`${label}：${skill.name}`}
      disabled={working}
      onClick={() => (decision === "reject" ? setRejecting(skill) : void decide(skill, decision))}
    >
      {label}
    </button>
  );
  const [ready, active, testing, inactive, gone] = [
    of("ready"),
    of("active"),
    of("testing"),
    of("inactive"),
    of("rejected", "discarded"),
  ];

  return (
    <main className="skills">
      <div className="column">
        <h1>Skill</h1>
        <p className="hint">
          你反复让 Polaris 做同一类事时，它会把做法写成一个 skill。草稿先经过检查和试跑，你同意以后才会在聊天里使用。
        </p>
        {found && !found.learning && (
          <p className="notice">这个服务器关掉了自动提炼，不会再写新的草稿。已经启用的照常使用。</p>
        )}
        {message && <p role="status">{message}</p>}
        {problem && (
          <p className="warning" role="alert">
            {problem}
            <button type="button" onClick={() => void load()}>
              重试
            </button>
          </p>
        )}
        {!found && !problem && <p className="status">正在加载…</p>}

        <Section title="等你决定" skills={ready}>
          {(skill) => {
            const base = skills.find(({ id }) => id === skill.base_id);
            const current = active.find(({ name }) => name === skill.name);
            return (
              <>
                <Title skill={skill}>
                  <span className="badge">
                    {skill.base_id ? `改进第 ${skill.base_version} 版` : "新的"}
                  </span>
                </Title>
                <h4>全文</h4>
                <pre className="data">{skill.text}</pre>
                {base && (
                  <Folded
                    title={`${base.status === "active" ? "现在的" : ""}第 ${base.version} 版`}
                    text={base.text}
                  />
                )}
                <Sources skill={skill} />
                <Trial skill={skill} />
                {base && base.status !== "active" && (
                  <p className="warning">
                    试跑比的是第 {base.version} 版，但它现在已经停用，
                    {current ? `正在用的是第 ${current.version} 版。` : "没有在用的版本。"}
                  </p>
                )}
                <div className="actions">
                  {button(skill, "enable", "启用", true)}
                  {button(skill, "reject", "不要")}
                </div>
              </>
            );
          }}
        </Section>

        <Section title="正在使用" skills={active}>
          {(skill) => (
            <>
              <Title skill={skill}>
                <span className="badge">第 {skill.version} 版</span>
              </Title>
              <Uses skill={skill} />
              {skill.uses.warning && (
                <p className="warning">⚠ 最近用到它的回答经常失败。可以停用它，或者回到旧版本。</p>
              )}
              <Details skill={skill} />
              <div className="actions">{button(skill, "disable", "停用")}</div>
            </>
          )}
        </Section>

        <Section title="正在试跑" skills={testing}>
          {(skill) => {
            const done = skill.trial.flatMap((task) => [task.without, task.with_skill]);
            return (
              <>
                <Title skill={skill} />
                <p className="hint">
                  {done.length
                    ? `已经跑完 ${done.filter(Boolean).length} / ${done.length} 次。`
                    : "正在出题。"}
                  今天的 token 用掉一半以后会暂停，第二天接着跑。连续 3 天没有进展就放弃。
                </p>
              </>
            );
          }}
        </Section>

        <Section title="停用的版本" skills={inactive}>
          {(skill) => (
            <>
              <Title skill={skill}>
                <span className="badge">第 {skill.version} 版</span>
              </Title>
              <Uses skill={skill} />
              <Details skill={skill} />
              <div className="actions">
                {button(
                  skill,
                  "enable",
                  active.some(({ name }) => name === skill.name) ? "回到这一版" : "重新启用",
                )}
              </div>
            </>
          )}
        </Section>

        {gone.length > 0 && (
          <details>
            <summary>没有用上的草稿（{gone.length}）</summary>
            <ul className="examples">
              {gone.map((skill) => (
                <li key={skill.id}>
                  <strong>{skill.name}</strong>：
                  {skill.status === "rejected"
                    ? "你不要"
                    : (REASONS[skill.reason ?? ""] ?? "没有通过检查")}
                  <span className="hint">（{skill.description}）</span>
                </li>
              ))}
            </ul>
          </details>
        )}

        {found && !skills.length && <p>还没有草稿。</p>}
        {found && (
          <p className="hint">
            最近 30 天有 {found.material.usable} 次回答可以当素材。同样的工具组合成功用过至少 3
            次，才会开始提炼。
            {found.material.left_out > 0 &&
              `另有 ${found.material.left_out} 次读过文档、网页或邮件这类外部内容，为了安全不拿来提炼。`}
          </p>
        )}
      </div>
      {rejecting && (
        <Dialog title={`不要 ${rejecting.name}？`} onClose={() => setRejecting(null)}>
          <p>这份草稿以后不能再启用，Polaris 也不会再提类似的。</p>
          <footer>
            <button type="button" onClick={() => setRejecting(null)}>
              取消
            </button>
            <button
              type="button"
              className="danger"
              onClick={() => {
                setRejecting(null);
                void decide(rejecting, "reject");
              }}
            >
              不要
            </button>
          </footer>
        </Dialog>
      )}
    </main>
  );
}

function Section({
  title,
  skills,
  children,
}: {
  title: string;
  skills: LearnedSkill[];
  children: (skill: LearnedSkill) => ReactNode;
}) {
  if (!skills.length) return null;
  return (
    <section aria-label={title}>
      <h2>{title}</h2>
      <ul className="cards">
        {skills.map((skill) => (
          <li key={skill.id}>{children(skill)}</li>
        ))}
      </ul>
    </section>
  );
}

function Title({ skill, children }: { skill: LearnedSkill; children?: ReactNode }) {
  return (
    <>
      <h3>
        {skill.name} {children}
      </h3>
      <p>{skill.description}</p>
    </>
  );
}

// As it is, not as Markdown: what is enabled is exactly this.
const Folded = ({ title, text }: { title: string; text: string }) => (
  <details>
    <summary>{title}</summary>
    <pre className="data">{text}</pre>
  </details>
);

function Details({ skill }: { skill: LearnedSkill }) {
  return (
    <>
      <Folded title="全文" text={skill.text} />
      <details>
        <summary>来源和试跑结果</summary>
        <Sources skill={skill} />
        <Trial skill={skill} />
      </details>
    </>
  );
}

function Sources({ skill }: { skill: LearnedSkill }) {
  return (
    <>
      <h4>来自这些对话</h4>
      <ul className="examples">
        {skill.sources.map(({ run_id, session_id, question }) => (
          <li key={run_id}>
            {session_id ? <a href={hashOf(session_id)}>{question}</a> : question}
          </li>
        ))}
      </ul>
    </>
  );
}

function Uses({ skill: { uses } }: { skill: LearnedSkill }) {
  if (!uses.runs) return <p className="hint">还没有回答用到它。</p>;
  return (
    <p className="hint">
      {uses.runs} 次回答用到它：成功 {uses.succeeded}，失败 {uses.failed}
      {uses.other > 0 && `，没跑完或停止 ${uses.other}`}
      {uses.tokens !== null && `。成功的平均 ${uses.tokens} token`}
    </p>
  );
}

const listed = (skills: TrialSkill[]) =>
  skills.map(({ name, version }) => `${name} 第 ${version} 版`).join("、");

function Trial({ skill }: { skill: LearnedSkill }) {
  const { comparison, trial, trial_skills, trial_left_out } = skill;
  if (!comparison) return null;
  const { tasks, without, with_skill, loaded, verdict } = comparison;
  // The versions that the runs really had, not the one that is active by now.
  const before = skill.base_id ? `第 ${skill.base_version} 版` : "没有它";
  const after = skill.base_id ? "新版本" : "有它";
  return (
    <>
      <h4>试跑结果</h4>
      <p className={verdict === "worse" || verdict === "costlier" ? "warning" : undefined}>
        {VERDICTS[verdict]}
      </p>
      {tasks > 0 && (
        <div className="table">
          <table>
            <thead>
              <tr>
                <th />
                <th>{before}</th>
                <th>{after}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>做对</th>
                <td>
                  {without.passed} / {tasks}
                </td>
                <td>
                  {with_skill.passed} / {tasks}
                </td>
              </tr>
              <tr>
                <th>平均 token</th>
                <td>{without.tokens}</td>
                <td>{with_skill.tokens}</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}
      <p className="hint">
        仅供参考：只有 {trial.length} 道题，每道每边只跑一次，题目和判分都由模型完成，会改动或外发数据的工具是模拟的。
        {tasks > 0 && `模型在 ${loaded} 道题里自己用上了它。`}
        {trial_skills.length > 0 &&
          `两边都带着开始试跑时启用的其他 skill：${listed(trial_skills)}。`}
        {trial_left_out.length > 0 &&
          `列表放不下，所以两边都没有带：${listed(trial_left_out)}。`}
      </p>
      <details>
        <summary>每道题</summary>
        <ul className="examples">
          {trial.map((task, number) => (
            <li key={number}>
              <Task task={task} before={before} after={after} />
            </li>
          ))}
        </ul>
      </details>
    </>
  );
}

const outcome = (run: TrialRun | null) =>
  !run ? "没有跑" : run.passed === null ? "没有判分" : run.passed ? "做对" : "没做对";

function Task({ task, before, after }: { task: TrialTask; before: string; after: string }) {
  return (
    <>
      {task.question}
      <p className="hint">
        要求：{task.expect.join("；")}
        <br />
        {before}：{outcome(task.without)}。{after}：{outcome(task.with_skill)}。
      </p>
    </>
  );
}
