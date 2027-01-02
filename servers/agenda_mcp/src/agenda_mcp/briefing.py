"""The daily briefing. Code writes it, not a model: it only lists what is saved, so it cannot
leave out or invent an appointment, and it costs nothing."""

from __future__ import annotations

from datetime import date, timedelta
from zoneinfo import ZoneInfo

from agenda_mcp.store import Item, MailRecord, Store
from agenda_mcp.times import WEEKDAYS, day_start, week_end

MAX_LINES = 15  # of one section
_CATEGORIES = {"job": "求职", "bill": "账单", "notice": "通知", "other": "其他"}
_BARE = {"ad": "广告", "code": "验证码"}


async def compose(store: Store, user_id: str, zone: ZoneInfo) -> str:
    now = store.clock()
    today = now.astimezone(zone).date()
    tomorrow, sunday = today + timedelta(days=1), week_end(today)
    start, middle = day_start(today, zone), day_start(tomorrow, zone)
    items_today = await store.between(user_id, start, middle)
    later = await store.between(user_id, middle, day_start(sunday + timedelta(days=1), zone))
    later = [item for item in later if item.slot.starts_at and item.slot.starts_at >= middle]
    overdue = [item for item in await store.overdue(user_id) if item not in items_today]
    undated = await store.undated(user_id)
    suggestions = await store.suggestions(user_id)
    yesterday = day_start(today - timedelta(days=1), zone)
    mails = await store.mails_between(user_id, yesterday, start)
    # Also those of this morning: until tomorrow is long if it was somebody else.
    alerts = await store.security_mails(user_id, yesterday, MAX_LINES + 1)
    troubled = await store.troubled_mails(user_id, yesterday)
    checked_at, problem = await store.mail_state(user_id)

    def lines(items: list[Item], *, with_day: bool = True) -> list[str]:
        return [_line(item, zone, with_day=with_day) for item in items]

    title = f"{today.month}月{today.day}日 {WEEKDAYS[today.weekday()]} 简报"
    parts = [title, _alert_section(alerts, zone)]
    parts.append(_section("今天", lines(items_today, with_day=False), "没有安排"))
    weekend = today.weekday() >= 5
    week = f"到下周日（{sunday.month}/{sunday.day}）" if weekend else "本周还有"
    parts.append(_section(week, lines(later), "没有安排"))
    parts.append(_section("已过期，还没完成", lines(overdue)))
    parts.append(_section("没有日期的待办", lines(undated)))
    waiting = [
        f"{line}\n  来自 {item.sender}：“{item.quote}”"
        for item, line in zip(suggestions, lines(suggestions), strict=True)
    ]
    parts.append(_section("待确认（从邮件里识别，确认后才进日程）", waiting))
    if checked_at or problem:
        parts.append(_mail_section(today - timedelta(days=1), mails))
    if troubled:
        more = " 等" if len(troubled) > 10 else ""
        parts.append(f"没能完整识别、请自己看一下的邮件：{'；'.join(troubled[:10])}{more}")
    if problem:
        parts.append(f"注意：现在读不了新邮件，{problem}。")
    return "\n\n".join(filter(None, parts))


def _section(name: str, lines: list[str], if_empty: str = "") -> str:
    if not lines:
        return f"【{name}】{if_empty}" if if_empty else ""
    shown = lines[:MAX_LINES]
    if len(lines) > MAX_LINES:
        shown.append("- 还有更多，可以在对话里查看")
    return "\n".join([f"【{name}】", *shown])


def _line(item: Item, zone: ZoneInfo, *, with_day: bool) -> str:
    slot = item.slot
    when = []
    if slot.starts_at:
        start = slot.starts_at.astimezone(zone)
        if with_day:
            when.append(f"{start.month}/{start.day} {WEEKDAYS[start.weekday()]}")
        if not slot.all_day:
            end = f"-{slot.ends_at.astimezone(zone):%H:%M}" if slot.ends_at else ""
            when.append(f"{start:%H:%M}{end}")
        if item.kind == "todo":
            when.append("截止")
    place = f"（{item.location}）" if item.location else ""
    return f"- {' '.join([*when, item.title])}{place}"


def _alert_section(mails: list[MailRecord], zone: ZoneInfo) -> str:
    lines = []
    for mail in mails:
        at = mail.received_at.astimezone(zone)
        lines.append(f"- {at.month}/{at.day} {at:%H:%M} {mail.sender}：{mail.summary}")
    if not lines:
        return ""
    # Such a mail can be a fake one, and then its link is the danger.
    advice = "不是你本人操作的话，请自己打开官网检查，不要点邮件里的链接。"
    return f"{_section('账号安全提醒', lines)}\n{advice}"


def _mail_section(day: date, mails: list[tuple[MailRecord, list[Item]]]) -> str:
    head = f"昨天的邮件（{day.month}/{day.day}，共 {len(mails)} 封）"
    lines = []
    for category, name in _CATEGORIES.items():
        lines += [
            f"- [{name}] {mail.sender}：{mail.summary}"
            for mail, _ in mails
            if mail.category == category
        ]
    lines = lines[:MAX_LINES] + (["- 其余的可以在对话里查看"] if len(lines) > MAX_LINES else [])
    alerts = sum(mail.category == "security" for mail, _ in mails)
    if alerts:
        lines.append(f"- [账号安全] {alerts} 封，见最上面")
    for category, name in _BARE.items():
        subjects = [mail.subject for mail, _ in mails if mail.category == category]
        if subjects:
            more = " 等" if len(subjects) > 5 else ""
            lines.append(f"- [{name}] {len(subjects)} 封：{'；'.join(subjects[:5])}{more}")
    return "\n".join([f"【{head}】", *lines])
