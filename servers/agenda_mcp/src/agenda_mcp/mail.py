"""Mail from a mailbox, reduced to what a model needs to see.

Nothing here can change a mailbox. Gmail enforces that too: the only permission that is asked
for is to read.
"""

from __future__ import annotations

import base64
import email
import hashlib
import html
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from email.policy import default
from email.utils import parseaddr
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

import httpx2

from agenda_mcp.titles import one_line

SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
TOKEN_URL = "https://oauth2.googleapis.com/token"
MAX_BODY_CHARS = 8_000  # more is mostly quoted mail and small print
MAX_SUBJECT_CHARS = 300
_MAX_RAW_CHARS = 30_000  # before masking makes it shorter
_MAX_HEADER_CHARS = 1_000
_API = "https://gmail.googleapis.com/gmail/v1/users/me/messages"


class MailboxError(Exception):
    """The mailbox cannot be read now. The message is for the user, in Chinese."""


@dataclass(frozen=True)
class Mail:
    """Already masked."""

    key: str
    sender: str
    sender_id: str
    subject: str
    received_at: datetime
    body: str
    has_code: bool = False  # a login code or the like; it is masked
    unreadable: bool = False


class Mailbox(Protocol):
    async def list(self, start: datetime, end: datetime) -> Sequence[str]:
        """The keys of what arrived then, the oldest first."""

    async def fetch(self, key: str) -> Mail: ...


class Folder:
    """Mails as ``.eml`` files, for tests and for trying it out. A file arrives when it is
    written."""

    def __init__(self, path: Path):
        self._path = path

    async def list(self, start: datetime, end: datetime) -> Sequence[str]:
        if not self._path.is_dir():
            raise MailboxError("邮件文件夹不存在")
        found = [(self._arrived(path), path.name) for path in self._path.glob("*.eml")]
        return [f"file:{name}" for arrived, name in sorted(found) if start <= arrived < end]

    async def fetch(self, key: str) -> Mail:
        path = self._path / Path(key.removeprefix("file:")).name
        return parse(key, path.read_bytes(), self._arrived(path))

    def _arrived(self, path: Path) -> datetime:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC)


class Gmail:
    """``token_file`` is written by ``gmail-login`` and holds the right to read, until the user
    takes it back in their Google account."""

    def __init__(self, client: httpx2.AsyncClient, token_file: Path):
        self._client = client
        self._token_file = token_file
        self._access: str | None = None

    async def list(self, start: datetime, end: datetime) -> Sequence[str]:
        # Mail to oneself is in "sent" and in the inbox, and that counts.
        query = (
            f"after:{int(start.timestamp()) - 1} before:{int(end.timestamp()) + 1} "
            "{in:inbox -in:sent} -in:draft"
        )
        keys: list[str] = []
        page: str | None = None
        while True:
            params = {"q": query, "maxResults": "100"} | ({"pageToken": page} if page else {})
            answer = await self._get(_API, params)
            keys += [f"gmail:{message['id']}" for message in answer.get("messages", [])]
            page = answer.get("nextPageToken")
            if not page:
                return keys[::-1]  # Gmail has the newest first

    async def fetch(self, key: str) -> Mail:
        answer = await self._get(f"{_API}/{key.removeprefix('gmail:')}", {"format": "raw"})
        received_at = datetime.fromtimestamp(int(answer["internalDate"]) / 1000, UTC)
        return parse(key, base64.urlsafe_b64decode(answer["raw"] + "=="), received_at)

    async def _get(self, url: str, params: dict[str, str]) -> dict[str, Any]:
        for fresh in (False, True):
            if fresh or self._access is None:
                self._access = await self._refresh()
            headers = {"Authorization": f"Bearer {self._access}"}
            answer = await self._send("GET", url, params=params, headers=headers)
            if answer.status_code == 401 and not fresh:
                continue
            if answer.status_code != 200:
                raise MailboxError(f"Gmail 返回错误 {answer.status_code}")
            found: dict[str, Any] = answer.json()
            return found
        raise AssertionError

    async def _refresh(self) -> str:
        try:
            saved = json.loads(self._token_file.read_text())
        except FileNotFoundError:
            raise MailboxError("还没有授权 Gmail，请运行 make agenda-gmail-login") from None
        data = {
            "grant_type": "refresh_token",
            "refresh_token": saved["refresh_token"],
            "client_id": saved["client_id"],
            "client_secret": saved["client_secret"],
        }
        answer = await self._send("POST", TOKEN_URL, data=data)
        if answer.status_code in {400, 401}:
            raise MailboxError("Gmail 授权已失效，请重新运行 make agenda-gmail-login")
        if answer.status_code != 200:
            raise MailboxError(f"Google 登录服务返回错误 {answer.status_code}")
        return str(answer.json()["access_token"])

    async def _send(self, method: str, url: str, **request: Any) -> httpx2.Response:
        try:
            return await self._client.request(method, url, **request)
        except httpx2.HTTPError as error:
            raise MailboxError(f"连不上 Gmail（{type(error).__name__}）") from None


def open_mailbox(where: str | None, client: httpx2.AsyncClient) -> Mailbox | None:
    """``AGENDA_MAILBOX``: ``gmail``, ``folder:<path>``, or nothing."""
    if not where:
        return None
    if where == "gmail":
        return Gmail(client, token_path())
    if where.startswith("folder:") and len(where) > len("folder:"):
        return Folder(Path(where.removeprefix("folder:")).expanduser())
    raise ValueError("AGENDA_MAILBOX must be gmail or folder:<path>")


def token_path() -> Path:
    named = os.environ.get("AGENDA_GMAIL_TOKEN_FILE") or "~/.config/polaris/gmail.json"
    return Path(named).expanduser()


# --- What a mail says ---


def parse(key: str, raw: bytes, received_at: datetime) -> Mail:
    """Never fails: anybody can send a mail that the parser of Python cannot take."""
    message = email.message_from_bytes(raw, policy=default)
    assert isinstance(message, EmailMessage)
    name, address = parseaddr(_header(message, "From"))
    domain = one_line(address.rpartition("@")[2]).lower()[:100]
    subject, code_in_subject = mask(_header(message, "Subject"))
    try:
        text = _text(message)
    except Exception:
        text, unreadable = "", True
    else:
        unreadable = False
    body, code_in_body = mask(text[:_MAX_RAW_CHARS])  # masking all of a huge mail takes long
    sender = mask(one_line(name))[0][:100]
    return Mail(
        key,
        f"{sender} ({domain})" if sender else domain or "?",
        hashlib.sha256(address.strip().lower().encode("utf-8", "replace")).hexdigest()[:32],
        one_line(subject)[:MAX_SUBJECT_CHARS] or "（无主题）",
        received_at,
        body[:MAX_BODY_CHARS],
        code_in_subject or code_in_body,
        unreadable,
    )


def _header(message: EmailMessage, name: str) -> str:
    try:
        return str(message[name] or "")[:_MAX_HEADER_CHARS]
    except Exception:  # a header that nobody should have sent
        return ""


def _text(message: EmailMessage) -> str:
    part = message.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        text = part.get_content()
    except (LookupError, ValueError):  # an unknown charset
        payload = part.get_payload(decode=True)
        text = payload.decode("utf-8", "replace") if isinstance(payload, bytes) else ""
    if part.get_content_subtype() == "html":
        text = _html_text(text)
    text = "".join(char for char in text if char in "\n\t" or char.isprintable())
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "title"}:
            self._hidden += 1
        elif tag in {"br", "p", "div", "tr", "li", "h1", "h2", "h3", "table"}:
            self.parts.append("\n")
        elif tag == "td":
            self.parts.append(" ")
        link = dict(attrs).get("href") if tag == "a" else None
        if link and link.startswith("https://"):
            self.parts.append(f" <{link}> ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "title"}:
            self._hidden = max(0, self._hidden - 1)
        elif tag in {"p", "div", "tr", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(data)


def _html_text(text: str) -> str:
    parser = _Text()
    parser.feed(text)
    parser.close()
    return html.unescape("".join(parser.parts))


# --- What nobody else needs to know ---

_CODE_WORDS = (
    r"验证码|校验码|动态码|动态密码|verification code|security code|passcode|"
    r"one[- ]time (?:code|password|pin)|\botp\b|login code|sign[- ]in code|access code"
)
# Only ASCII letters end a number or an address: Chinese has no spaces around them.
# The word and then the code, or the other way round. A code has a digit in it.
_CODE = r"(?<![A-Z0-9_-])(?=[A-Z-]*\d)(?:[A-Z0-9]{4,8}|\d{3}[- ]\d{3})(?![A-Z0-9_-]|\s?年)"
_CODE_AFTER = re.compile(rf"((?:{_CODE_WORDS})[^\n\d]{{0,30}}\n?[^\n\d]{{0,10}}?){_CODE}", re.I)
_CODE_BEFORE = re.compile(rf"{_CODE}([^\n\d]{{0,20}}(?:{_CODE_WORDS}))", re.I)
# Numbers of parcels: by the word before them, or by the form that a carrier gives them. With one
# of them, and often without a login, anybody can see where a parcel is and to which town it goes.
_PARCEL_WORDS = (
    r"(?:运|物流|包裹)单号|快递(?:单号|编号|号)?|(?<![A-Z])(?:waybill|"
    r"tracking(?: ?(?:numbers?|no\b\.?|id|code|#))?|track your (?:package|parcel|shipment|order))"
)
# Not a day with a time, such as 202612301400, and not 0900-1800.
_PARCEL_NUMBER = (
    r"(?<![A-Z0-9])(?!20\d\d[01]\d[0-3]\d[0-2]\d(?:[0-5]\d){0,2}(?![A-Z0-9]))"
    r"(?:\d{4}(?:[ -]\d{4}){2,9}(?:[ -]\d{1,4})?|(?=[A-Z]{0,6}\d)[A-Z0-9]{10,40})(?![A-Z0-9])"
)
_PARCEL = re.compile(
    rf"((?:{_PARCEL_WORDS})[^\n\d]{{0,30}}\n?[^\n\d]{{0,10}}?){_PARCEL_NUMBER}"
    rf"(?:(?:\s?[,，、;；/&]\s?|\s?(?:and|和)\s?){_PARCEL_NUMBER})*",
    re.I,
)
_MASKS = [
    (
        re.compile(
            r"(https?://[^\s<>\"?#]{1,2000})[?#](?:[!-;=?-~]|[^\x00-\x7f，。；！？、）】》\s]{1,200}(?=[&=%]))*"
        ),
        r"\1",
    ),  # links carry keys
    (re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@([\w-]+\.[\w.-]+)", re.A), r"[邮箱]@\1"),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:1Z(?: ?[0-9A-Z]){16}|SF(?: ?\d){12,15}|"
            r"[A-Z]{2} ?\d{3} ?\d{3} ?\d{3} ?[A-Z]{2}|[A-Z]{2,4}\d{10,15})"
            r"(?![A-Za-z0-9])"
        ),
        "[单号]",
    ),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?![A-Za-z0-9])"), "[号码]"),  # a Chinese identity number
    (re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[号码]"),  # an American one
    (re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?!\d)"), "[电话]"),
    (re.compile(r"(?<![\d-])(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)"), "[电话]"),
    # Cards, accounts and parcels
    (
        re.compile(r"(?<!\d)(?:\d{13,40}|\d{4}([ -])(?:\d{4}\1){2,8}\d{1,4})(?!\d)"),
        "[号码]",
    ),
    (re.compile(r"(?<!\d)\d{4}[ -]\d{6}[ -]\d{5}(?!\d)"), "[号码]"),
    (_PARCEL, r"\1[单号]"),
]


def mask(text: str) -> tuple[str, bool]:
    """Before a model or the database gets it. It finds the usual forms, not everything.

    Also: was there a login code?
    """
    for pattern, instead in _MASKS:
        text = pattern.sub(instead, text)
    text, after = _CODE_AFTER.subn(r"\1[验证码]", text)
    text, before = _CODE_BEFORE.subn(r"[验证码]\1", text)
    return text, bool(after or before)
