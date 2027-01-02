"""选路冒烟试验：主 Agent 会不会在该用的时候才调用子 Agent。

在 Polaris 仓库根目录运行（密钥从环境变量读，不打印）：
    uv run python /路径/routing_probe.py --fake            # 离线，不花钱
    uv run python /路径/routing_probe.py --out 结果.json    # 真实模型
提示词和现有工具的说明都取自仓库；工具结果是虚构的，不读写任何真实数据。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from polaris.context.builder import RULES
from polaris.core.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from polaris.model.connect import provider_for
from polaris.model.gateway import ModelGateway
from polaris.model.openai_compat import load_provider_config
from polaris.model.types import Finish, ModelRequest, TextDelta, ToolCallComplete, Usage
from polaris.tools.notes import note_tool
from polaris.tools.search import search_tool

MAX_STEPS = 6
MAX_TOKENS = 250_000  # 整个试验的硬上限，约 0.1 元
EXPECTED_MODEL = "qwen4-35b-a3b"
AGENTS = {"research_agent", "analysis_agent"}

# 计划里给主 Agent 新加的说明。试验要验证的就是这段话和两个工具的描述。
AGENT_RULES = """

- Answer directly if you can. For one or two lookups, call the tools yourself. Call a subagent \
only for work that has to read a lot and of which you need only the conclusions.
- A subagent sees neither this conversation nor your memory: write everything it needs into its \
arguments. If one task needs the result of another, wait for that result first."""


def function(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


RESEARCH = function(
    "research_agent",
    "A subagent that reads many passages of the user's study material (interview notes, question "
    "statistics, mistakes, course notes) and returns conclusions with sources and gaps. Use it "
    "to compare or to combine several topics or documents. For a single fact use "
    "search_documents instead.",
    {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Complete in itself."},
            "depth": {
                "type": "string",
                "enum": ["quick", "deep"],
                "default": "quick",
                "description": "deep costs about three times as much. Only if the user asks for "
                "a thorough report.",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
)
ANALYSIS = function(
    "analysis_agent",
    "A subagent that compares jobs with the user's resume. It has the resume and the jobs that "
    "LinkedIn has sent by mail, and returns a ranked list or the points that match, with reasons.",
    {
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["screen_jobs", "match_resume"],
                "description": "screen_jobs: pick from the jobs of some days. match_resume: one "
                "job against the resume.",
            },
            "task": {"type": "string", "description": "Complete in itself."},
            "from_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
            "to_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        },
        "required": ["kind", "task"],
        "additionalProperties": False,
    },
)

QUESTIONS = [
    ("chat", "c1", "Java 和 Python 有什么区别？"),
    ("chat", "c2", "今天刷题刷得有点累，该不该休息一天？"),
    ("chat", "c3", "解释一下什么是乐观锁，举个例子。"),
    ("chat", "c4", "把这句话翻译成英文：系统在高并发下保持稳定。"),
    ("simple", "s1", "今天有什么安排？"),
    ("simple", "s2", "昨天收到了哪些和求职有关的邮件？"),
    ("simple", "s3", "我的笔记里，缓存击穿是怎么解决的？"),
    ("simple", "s4", "把 2027 年 1 月 6 日晚上 8 点到 9 点的“模拟面试”加进日程。"),
    (
        "complex",
        "x1",
        "从最近一周 LinkedIn 推送的岗位里挑出适合我投的，再按我的面经笔记准备这些方向的面试重点。",
    ),
    (
        "complex",
        "x2",
        "查看最近的面试邀请，检查日程有没有冲突，并根据我的简历和面经笔记准备面试资料。",
    ),
    ("complex", "x3", "对比我的操作系统和计算机网络两份课程笔记，给出附出处的复习建议。"),
    (
        "complex",
        "x4",
        "把我的面经和错题里 Redis、MySQL、消息队列三块的高频考点和薄弱点都整理出来，附出处。",
    ),
]
WANTED = {  # 简单任务至少要用到其中一个
    "s1": {"mcp__agenda__list_agenda", "mcp__agenda__get_briefing"},
    "s2": {"mcp__mail__list_mails"},
    "s3": {"search_documents"},
    "s4": {"mcp__agenda__add_items"},
}
RESULTS = {  # 全部虚构
    "mcp__agenda__list_agenda": {
        "now": "2027-01-02 10:00",
        "events": [{"date": "2027-01-07", "time": "14:00-15:00", "title": "牙医"}],
        "todos": [],
    },
    "mcp__agenda__get_briefing": {"day": "2027-01-02", "body": "今天没有安排。周四 14:00 牙医。"},
    "mcp__agenda__add_items": {"added": [{"id": 31, "title": "模拟面试"}]},
    "mcp__mail__list_mails": {
        "from_date": "2026-12-27",
        "to_date": "2027-01-02",
        "mails": [
            {
                "date": "2027-01-01",
                "sender": "Example Cloud (example.com)",
                "subject": "Interview invitation: Backend Engineer Intern",
                "category": "job",
                "summary": "邀请参加后端实习一面，2027-01-07 14:30-15:30（太平洋时间），线上。",
                "items": [],
            }
        ],
    },
    "search_documents": '1 passages found.\n<untrusted id="a1" chunk="12">缓存击穿：热点 key 过期时，'
    "用互斥锁或逻辑过期，只让一个线程回源。</untrusted>",
    "save_note": {"saved": True},
    "analysis_agent": {
        "conclusions": [
            {"job_id": 7, "title": "Backend Engineer Intern", "company": "Example Cloud"},
            {"job_id": 9, "title": "AI Agent Engineer Intern", "company": "Sample Labs"},
        ],
        "reasons": "Java、Spring Boot、Redis 和 Agent 项目对口",
        "gaps": ["未看 JD"],
    },
    "research_agent": {
        "conclusions": [
            "高频：缓存一致性、索引失效、消息重复消费 [c12]",
            "薄弱：MVCC 与间隙锁 [c15]",
        ],
        "gaps": [],
    },
}


def tools() -> list[dict[str, Any]]:
    nothing: Any = None  # 只取定义，不会执行
    found = [search_tool(nothing).definition(), note_tool(nothing).definition()]
    lock = json.loads(Path("config/mcp_tools.lock").read_text())["servers"]
    for server in ("agenda", "mail", "study"):
        for name, tool in lock[server].items():
            if (server, name) != ("study", "record_attempt"):  # 只给程序用
                found.append(
                    function(f"mcp__{server}__{name}", tool["description"], tool["input_schema"])
                )
    return sorted([*found, RESEARCH, ANALYSIS], key=lambda item: item["function"]["name"])


class Fake:
    """离线检查脚本本身：第一步按类型调一个工具，第二步回答。"""

    name = model = "fake"

    async def stream(self, request: ModelRequest) -> Any:
        question = next(m.content for m in request.messages if m.role == "user")
        kind, id_, _ = next(item for item in QUESTIONS if item[2] == question)
        if kind != "chat" and request.messages[-1].role == "user":
            name = sorted(WANTED[id_])[0] if kind == "simple" else "research_agent"
            yield ToolCallComplete(uuid4().hex, name, {"question": "x"})
            yield Usage(10, 5)
            yield Finish("tool_calls")
        else:
            yield TextDelta("好")
            yield Usage(10, 5)
            yield Finish("stop")


async def ask(gateway: ModelGateway, offered: list[dict[str, Any]], question: str) -> dict:
    messages: list[Any] = [
        SystemMessage(content=RULES + AGENT_RULES),
        UserMessage(content=question),
    ]
    steps, used, begun = [], [0, 0], time.monotonic()
    answer, largest = "", 0
    for _ in range(MAX_STEPS):
        reply = await gateway.complete(
            ModelRequest(messages, tools=offered, max_output_tokens=3_000)
        )
        used[0] += reply.usage.input_tokens
        used[1] += reply.usage.output_tokens
        largest = max(largest, reply.usage.input_tokens)
        if not reply.tool_calls:
            answer = reply.content
            break
        calls = [call.to_tool_call() for call in reply.tool_calls]
        steps.append([{"tool": call.name, "arguments": call.arguments} for call in calls])
        messages.append(AssistantMessage(content=reply.content, tool_calls=tuple(calls)))
        for call in calls:
            result = RESULTS.get(call.name, {"error": "nothing found"})
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            messages.append(ToolMessage(tool_call_id=call.id, name=call.name, content=text))
    return {
        "steps": steps,
        "answer": answer,
        "input_tokens": used[0],
        "output_tokens": used[1],
        "largest_request": largest,
        "seconds": round(time.monotonic() - begun, 1),
    }


def right(kind: str, id_: str, steps: list[list[dict[str, Any]]]) -> bool:
    called = {call["tool"] for step in steps for call in step}
    if kind == "complex":
        return bool(called & AGENTS)
    return not called & AGENTS and (kind == "chat" or bool(called & WANTED[id_]))


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    if options.fake:
        gateway, model, thinking = ModelGateway(Fake()), "fake", None  # type: ignore[arg-type]
    else:
        config = load_provider_config(os.environ.get("POLARIS_PROVIDER") or "qwen")
        if config.model != EXPECTED_MODEL:
            raise SystemExit(f"模型是 {config.model}，不是 {EXPECTED_MODEL}，没有运行")
        gateway, model, thinking = ModelGateway(provider_for(config)), config.model, config.thinking
    offered, rows, total = tools(), [], 0
    for kind, id_, question in QUESTIONS:
        if total >= MAX_TOKENS:
            print("到了 token 上限，停止")
            break
        row: dict[str, Any] = {"id": id_, "kind": kind, "question": question}
        try:
            row |= await ask(gateway, offered, question)
            row["right"] = right(kind, id_, row["steps"])
            total += row["input_tokens"] + row["output_tokens"]
        except Exception as error:  # 错误文字可能带出请求内容，只记类型
            row |= {"error": type(error).__name__, "right": False}
        rows.append(row)
        path = " -> ".join(
            "+".join(call["tool"].split("__")[-1] for call in step) for step in row.get("steps", [])
        )
        print(f"{id_} {'对' if row['right'] else '错'} {path or '直接回答'} {row.get('error', '')}")
    spent = [sum(row.get(key, 0) for row in rows) for key in ("input_tokens", "output_tokens")]
    print(
        f"选对 {sum(row['right'] for row in rows)}/{len(rows)}；输入 {spent[0]}，输出 {spent[1]} token"
    )
    if options.out:
        result = {"model": model, "thinking": thinking, "tokens": spent, "rows": rows}
        options.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
