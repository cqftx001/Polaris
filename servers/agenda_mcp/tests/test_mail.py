"""Masking, parsing, the folder and Gmail (with an invented Google)."""

from __future__ import annotations

import base64
import json
import os
import stat
import threading
import time
import webbrowser
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest

from agenda_mcp import gmail_login
from agenda_mcp.mail import (
    MAX_BODY_CHARS,
    SCOPE,
    Folder,
    Gmail,
    MailboxError,
    mask,
    open_mailbox,
    parse,
)

NOW = datetime(2026, 12, 28, 16, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("验证码：482913，5 分钟内有效", "验证码：[验证码]，5 分钟内有效"),
        ("Your verification code is\nG7K2P9", "Your verification code is\n[验证码]"),
        ("123 456 is your security code", "[验证码] is your security code"),
        ("电话 138 1234 5678 或 +8613812345678", "电话 [电话] 或 [电话]"),
        ("call (415) 555-1234 or 415-555-1234", "call [电话] or [电话]"),
        ("卡号 6222 0212 3456 7890 123", "卡号 [号码]"),
        ("身份证 11010119900307123X", "身份证 [号码]"),
        ("SSN 123-45-6789", "SSN [号码]"),
        ("https://a.example/j/1?pwd=x&y=1 好", "https://a.example/j/1 好"),
        ("写信给 hr.wang@corp.example", "写信给 [邮箱]@corp.example"),
        ("您的验证码是482913请勿泄露", "您的验证码是[验证码]请勿泄露"),
        ("482913是您的验证码", "[验证码]是您的验证码"),
        (
            "请在12月30日前发送到hr@corp.example。谢谢",
            "请在12月30日前发送到[邮箱]@corp.example。谢谢",
        ),
        (
            "https://a.example/t?id=abc，请于12月30日23:59前完成",
            "https://a.example/t，请于12月30日23:59前完成",
        ),
        ("https://a.cn/j?name=张三&token=SECRET1 好", "https://a.cn/j 好"),
        ("https://a.cn/t?id=abc请于12月30日前完成", "https://a.cn/t请于12月30日前完成"),
        ("身份证11010119900307123X有误", "身份证[号码]有误"),
        ("arriving by 9:00pm 9400100000000000000000", "arriving by 9:00pm [号码]"),
        ("Track 9400 1000 0000 0000 0000 00 now", "Track [号码] now"),
        ("https://p.example/track/9400100000000000000000?x=1", "https://p.example/track/[号码]"),
        ("UPS 1Z999AA10123456784, 1Z 999 AA1 01 2345 6784.", "UPS [单号], [单号]."),
        ("LX123456789CN 已到达，SF1234567890123已签收", "[单号] 已到达，[单号]已签收"),
        ("Tracking number: 123456789012 is on its way", "Tracking number: [单号] is on its way"),
        ("Tracking ID\n1234 5678 9012\nby Monday", "Tracking ID\n[单号]\nby Monday"),
        ("你的tracking number是1234567890", "你的tracking number是[单号]"),
        ("快递单号：SF 123 456 789 0123", "快递单号：[单号]"),
        ("顺丰快递 SF 1234 5678 9012，EMS EA 123 456 789 CN", "顺丰快递 [单号]，EMS [单号]"),
        ("中通快递 781234567890", "中通快递 [单号]"),
        ("快递编号：781234567890", "快递编号：[单号]"),
        ("Track your package: 781234567890", "Track your package: [单号]"),
        ("tracking numbers: 1234567890, 9876543210 today", "tracking numbers: [单号] today"),
        ("快递单号1234567890，预计12月30日送达", "快递单号[单号]，预计12月30日送达"),
    ],
)
def test_masking(text: str, masked: str) -> None:
    assert mask(text)[0] == masked


@pytest.mark.parametrize(
    "text",
    [
        "2026-12-30 14:00-15:00，2026-12-31 2027-01-01",
        "12月30日（周三）下午 2:00-3:00，共 105 分钟",
        "截止 2026/12/30 23:59，奖金 5000 元",
        "please send your code by 2026-12-30",
        "验证码。报名截止日期：2027年1月5日",
        "快递单号稍后发送，预计2026年12月30日送达",
        "Tracking: expected 2026-12-30 by 9:00pm, order 4471",
        "Tracking information will follow by December 30, 2026",
        "快递单号稍后发送，派送时间 0900-1800",
        "快递单号稍后发送，面试时间 202612301400",
        "Tracking: delivery window 1000-1400",
        "账单号 2026123000，工单号 2026123000",
        "订单号 20261230，Ref 131545，JOB20261230",
    ],
)
def test_dates_stay(text: str) -> None:
    assert mask(text) == (text, False)


def raw(body: str, subtype: str = "plain", **headers: str) -> bytes:
    mail = EmailMessage()
    mail["From"] = headers.get("sender", "小王 <wang@Corp.example>")
    mail["Subject"] = headers.get("subject", "你好")
    mail.set_content(body, subtype=subtype)
    return mail.as_bytes()


def test_parsing() -> None:
    mail = parse("k", raw("第一行\n\n  第二行 "), NOW)
    assert mail.sender == "小王 (corp.example)" and "wang" not in mail.sender_id
    assert (mail.subject, mail.body) == ("你好", "第一行\n第二行")
    page = "<style>x{}</style><p>面试 <b>周三</b></p><script>bad()</script><a href='https://a.example/?k=1'>链接</a>"
    assert parse("k", raw(page, "html"), NOW).body == "面试 周三\n<https://a.example/> 链接"
    broken = (
        b"From: \xff\xfe <a@\nSubject: =?nope?b?!!?=\nContent-Type: text/plain; charset=nope\n\nhi"
    )
    assert parse("k", broken, NOW).body == "hi"
    assert parse("k", b"", NOW).subject == "（无主题）"


def test_mails_that_break_the_parser() -> None:
    assert parse("k", b"From: a@[\nSubject: x\n\nhi", NOW).body == "hi"
    broken = parse("k", b"Subject: x\nContent-Disposition: [@,/utf-8[;a*\n\nhi", NOW)
    assert broken.unreadable or broken.body == "hi"


def test_a_huge_mail_does_not_take_long() -> None:
    began = time.monotonic()
    for text in (
        "a" * 1_000_000,
        "1-" * 500_000,
        "https://a?" * 100_000,
        "验证码" * 300_000,
        "1Z" * 500_000,
        "tracking" * 120_000,
        "快递1234567890," * 60_000,
    ):
        assert len(parse("k", raw(text), NOW).body) <= MAX_BODY_CHARS
    assert time.monotonic() - began < 5


async def test_folder(tmp_path: Path) -> None:
    for name, hours in (("b", 1), ("a", 2), ("old", 48)):
        path = tmp_path / f"{name}.eml"
        path.write_bytes(raw(name))
        stamp = (NOW - timedelta(hours=hours)).timestamp()
        os.utime(path, (stamp, stamp))
    folder = Folder(tmp_path)
    keys = await folder.list(NOW - timedelta(days=1), NOW)
    assert keys == ["file:a.eml", "file:b.eml"]
    assert (await folder.fetch(keys[0])).body == "a"
    with pytest.raises(MailboxError):
        await Folder(tmp_path / "none").list(NOW, NOW)


class Google:
    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.valid = "access-1"
        self.revoked = False

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if request.url.host == "oauth2.googleapis.com":
            if self.revoked:
                return httpx2.Response(400, json={"error": "invalid_grant"})
            return httpx2.Response(200, json={"access_token": self.valid})
        if request.headers["Authorization"] != f"Bearer {self.valid}":
            return httpx2.Response(401)
        if request.url.path.endswith("/messages"):
            if "pageToken" in request.url.params:
                return httpx2.Response(200, json={"messages": [{"id": "1"}]})
            found = {"messages": [{"id": "3"}, {"id": "2"}], "nextPageToken": "p"}
            return httpx2.Response(200, json=found)
        body = base64.urlsafe_b64encode(raw("正文")).decode().rstrip("=")
        return httpx2.Response(200, json={"raw": body, "internalDate": "1798300000000"})


async def test_gmail(tmp_path: Path) -> None:
    google, token = Google(), tmp_path / "gmail.json"
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(google)) as client:
        gmail = Gmail(client, token)
        with pytest.raises(MailboxError, match="还没有授权"):
            await gmail.list(NOW, NOW)
        token.write_text('{"refresh_token": "r", "client_id": "i", "client_secret": "s"}')
        assert await gmail.list(NOW, NOW) == ["gmail:1", "gmail:2", "gmail:3"]
        google.valid = "access-2"  # the first one has run out
        mail = await gmail.fetch("gmail:1")
        assert (mail.key, mail.body) == ("gmail:1", "正文")
        assert mail.received_at == datetime.fromtimestamp(1798300000, UTC)
        google.valid, google.revoked = "access-3", True
        with pytest.raises(MailboxError, match="重新运行"):
            await gmail.fetch("gmail:1")
    asked = [r for r in google.requests if r.url.host == "gmail.googleapis.com"]
    assert {r.method for r in asked} == {"GET"}  # it never changes anything


async def test_which_mailbox() -> None:
    async with httpx2.AsyncClient() as client:
        assert open_mailbox("", client) is None
        assert isinstance(open_mailbox("gmail", client), Gmail)
        assert isinstance(open_mailbox("folder:/tmp", client), Folder)
        with pytest.raises(ValueError):
            open_mailbox("outlook", client)


def test_signing_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client_file, token = tmp_path / "client.json", tmp_path / "new" / "gmail.json"
    client_file.write_text(json.dumps({"installed": {"client_id": "i", "client_secret": "s"}}))
    monkeypatch.setenv("AGENDA_GMAIL_TOKEN_FILE", str(token))
    answer = {"scope": SCOPE, "refresh_token": "r", "access_token": "a"}
    posted: list[dict[str, str]] = []

    def browser(url: str) -> bool:
        query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        assert query["scope"] == SCOPE and query["code_challenge_method"] == "S256"

        def come_back() -> None:
            back = query["redirect_uri"]
            assert httpx2.get(back, params={"state": "wrong", "code": "bad"}).status_code == 404
            assert httpx2.get(back, params={"state": query["state"], "code": "c"}).is_success

        threading.Thread(target=come_back).start()
        return True

    def post(url: str, data: dict[str, str], timeout: float) -> httpx2.Response:
        posted.append(data)
        return httpx2.Response(200, json=answer)

    monkeypatch.setattr(webbrowser, "open", browser)
    monkeypatch.setattr(httpx2, "post", post)
    gmail_login.login(client_file)
    assert posted[0]["code"] == "c"
    assert json.loads(token.read_text())["refresh_token"] == "r"
    assert stat.S_IMODE(token.stat().st_mode) == 0o600

    token.unlink()
    answer["scope"] = f"{SCOPE} https://mail.google.com/"  # more than was asked for
    with pytest.raises(gmail_login.LoginError, match="more than that"):
        gmail_login.login(client_file)
    assert not token.exists()
