"""Turn raw RFC 822 bytes from a Takeout mbox into a plain record.

Parsing uses the compat32 policy, which never raises on malformed headers; headers are
decoded explicitly. Bodies come from the message's own text parts only: an attached
message (message/rfc822) is listed as an attachment, not read as body text.
"""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email import message_from_bytes
from email.header import decode_header, make_header
from email.message import Message
from email.policy import compat32
from email.utils import getaddresses, parseaddr, parsedate_to_datetime

ID_IN_BRACKETS = re.compile(r"<([^<>\s]+)>")
FOLD = re.compile(r"\r?\n(?=[ \t])")


@dataclass
class Msg:
    id: str
    location: str
    thread_id: str
    date: str
    ts: float
    from_name: str
    from_addr: str
    to: list[str]
    cc: list[str]
    bcc: list[str]
    reply_to: list[str]
    subject: str
    in_reply_to: list[str]
    references: list[str]
    labels: list[str]
    headers: dict[str, str]
    plain: str | None
    html: str | None
    has_calendar: bool
    plain_flowed: bool
    attachments: list[str]
    attached_messages: int
    id_synthetic: bool = False
    # Filled in later by the importer.
    own: bool = False
    automated: str | None = None
    body: str = ""
    rendered: str = ""
    history_text: str | None = None
    flags: dict = field(default_factory=dict)

    def label_set(self) -> set[str]:
        return {label.lower() for label in self.labels}

    @property
    def sent(self) -> bool:
        return bool(self.label_set() & {"sent", "sent mail", "sent messages"})

    @property
    def draft(self) -> bool:
        return bool(self.label_set() & {"draft", "drafts"})

    @property
    def chat(self) -> bool:
        return bool(self.label_set() & {"chat", "chats"})

    @property
    def spam(self) -> bool:
        return "spam" in self.label_set()

    @property
    def trash(self) -> bool:
        return bool(self.label_set() & {"trash", "bin"})


def header_text(message: Message, name: str) -> str:
    value = message.get(name)
    if value is None:
        return ""
    value = FOLD.sub("", str(value))
    try:
        return str(make_header(decode_header(value))).strip()
    except Exception:
        return value.strip()


def addresses(message: Message, name: str) -> list[str]:
    values = [FOLD.sub("", str(v)) for v in message.get_all(name, [])]
    return [addr.lower() for _, addr in getaddresses(values) if "@" in addr]


def message_ids(value: str) -> list[str]:
    found = ID_IN_BRACKETS.findall(value)
    if found:
        return found
    return [token for token in value.split() if "@" in token]


def parse_labels(value: str) -> list[str]:
    if not value:
        return []
    return [label.strip() for label in next(csv.reader([value])) if label.strip()]


def _parse_date(message: Message, from_line: bytes) -> datetime | None:
    raw = header_text(message, "Date")
    if raw:
        try:
            parsed = parsedate_to_datetime(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except (TypeError, ValueError, IndexError, OverflowError):
            pass
    parts = from_line.decode("ascii", "replace").split()
    for fmt, count in (("%a %b %d %H:%M:%S %z %Y", 6), ("%a %b %d %H:%M:%S %Y", 5)):
        try:
            parsed = datetime.strptime(" ".join(parts[2:2 + count]), fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def _decode_part(part: Message) -> str:
    payload = part.get_payload(decode=True)
    if payload is None:
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _collect(part: Message, plains: list[str], htmls: list[str], attachments: list[str],
             state: dict) -> None:
    ctype = part.get_content_type()
    if ctype == "message/rfc822":
        state["attached_messages"] += 1
        return
    if part.is_multipart():
        for sub in part.get_payload():
            if isinstance(sub, Message):
                _collect(sub, plains, htmls, attachments, state)
        return
    disposition = (part.get("Content-Disposition") or "").split(";")[0].strip().lower()
    filename = part.get_filename()
    if ctype == "text/calendar":
        state["calendar"] = True
    if disposition == "attachment" or (filename and ctype not in ("text/plain", "text/html")):
        if filename:
            try:
                attachments.append(str(make_header(decode_header(filename))))
            except Exception:
                attachments.append(filename)
        return
    if ctype == "text/plain":
        plains.append(_decode_part(part))
        if (part.get_param("format") or "").lower() == "flowed":
            state["flowed"] = True
    elif ctype == "text/html":
        htmls.append(_decode_part(part))


KEPT_HEADERS = (
    "auto-submitted", "precedence", "list-unsubscribe", "list-id", "x-mailer", "user-agent",
    "x-autoreply", "x-autorespond", "x-auto-response-suppress", "content-type",
)


def parse_message(location: str, from_line: bytes, raw: bytes) -> Msg:
    message = message_from_bytes(raw, policy=compat32)
    plains: list[str] = []
    htmls: list[str] = []
    attachments: list[str] = []
    state = {"attached_messages": 0, "calendar": False, "flowed": False}
    _collect(message, plains, htmls, attachments, state)

    when = _parse_date(message, from_line)
    from_name, from_addr = parseaddr(header_text(message, "From"))
    msg_id_values = message_ids(header_text(message, "Message-ID"))
    synthetic = not msg_id_values
    if synthetic:
        digest = hashlib.sha1(
            "|".join(header_text(message, h) for h in ("Date", "From", "To", "Subject")).encode()
            + raw[:4096]
        ).hexdigest()[:20]
        msg_id = f"synthetic-{digest}"
    else:
        msg_id = msg_id_values[0]

    return Msg(
        id=msg_id,
        location=location,
        thread_id=header_text(message, "X-GM-THRID"),
        date=when.isoformat() if when else "",
        ts=when.timestamp() if when else 0.0,
        from_name=from_name,
        from_addr=from_addr.lower(),
        to=addresses(message, "To"),
        cc=addresses(message, "Cc"),
        bcc=addresses(message, "Bcc"),
        reply_to=addresses(message, "Reply-To"),
        subject=header_text(message, "Subject"),
        in_reply_to=message_ids(header_text(message, "In-Reply-To")),
        references=message_ids(header_text(message, "References")),
        labels=parse_labels(header_text(message, "X-Gmail-Labels")),
        headers={h: header_text(message, h) for h in KEPT_HEADERS if message.get(h) is not None},
        plain="\n".join(plains) if plains else None,
        html="\n".join(htmls) if htmls else None,
        has_calendar=state["calendar"],
        plain_flowed=state["flowed"],
        attachments=attachments,
        attached_messages=state["attached_messages"],
        id_synthetic=synthetic,
    )
