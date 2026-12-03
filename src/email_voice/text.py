"""Recover what the writer typed: body text without quoted history, signatures or footers.

The HTML part is preferred because Gmail's plain-text part is hard-wrapped at about 76
characters. Quoted history is rendered with "> " prefixes in both paths, so one set of
text rules handles Gmail, Outlook and Apple Mail. Inline replies keep the quoted lines
they answer; every other reply loses everything from the attribution line down.
Greetings, sign-offs, paragraph breaks and punctuation are left exactly as written.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

VOID = {"br", "img", "hr", "meta", "link", "input", "wbr", "col", "area", "base", "source"}
SKIP_TAGS = {"style", "script", "head", "title", "xml", "o:p"}
BLOCK = {"div", "p", "tr", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6",
         "pre", "section", "article", "header", "footer", "blockquote", "center", "dl", "dt", "dd"}
PARAGRAPH = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "table"}
SIGNATURE_CLASSES = ("gmail_signature",)
QUOTE_CLASSES = ("yahoo_quoted",)
STOP_IDS = ("appendonsend", "divrplyfwdmsg", "mail-editor-reference-message-container")
ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")


class _HtmlToText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.cur = ""
        self.cur_depth = 0
        self.stack: list[tuple[str, bool, bool]] = []  # tag, skip, quote
        self.lists: list[list] = []  # [kind, counter]
        self.stopped = False
        self.dropped_signature = False

    @property
    def skipping(self) -> bool:
        return self.stopped or any(skip for _, skip, _ in self.stack)

    @property
    def depth(self) -> int:
        return sum(1 for _, _, quote in self.stack if quote)

    def _push(self) -> None:
        depth = self.cur_depth if self.cur.strip() else self.depth
        prefix = "> " * depth
        self.lines.append((prefix + self.cur.strip()).rstrip() if depth else self.cur.strip())
        self.cur = ""

    def _block(self) -> None:
        if self.cur.strip():
            self._push()
        else:
            self.cur = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        if self.stopped:
            return
        attr = {k.lower(): (v or "") for k, v in attrs}
        classes = attr.get("class", "").lower()
        ident = attr.get("id", "").lower()
        if ident in STOP_IDS or "outlookmessageheader" in classes:
            self._block()
            self.stopped = True
            return
        if tag == "br":
            if not self.skipping:
                self._push()
            return
        if tag == "hr":
            if not self.skipping:
                self._block()
            return
        if tag in VOID:
            return
        if tag in ("td", "th") and self.cur.strip() and not self.skipping:
            self.cur += " "
        skip = tag in SKIP_TAGS or any(c in classes for c in SIGNATURE_CLASSES) \
            or attr.get("data-smartmail") == "gmail_signature"
        if skip and any(c in classes for c in SIGNATURE_CLASSES):
            self.dropped_signature = True
        quote = tag == "blockquote" or any(c in classes for c in QUOTE_CLASSES)
        if not self.skipping and (tag in BLOCK or quote):
            self._block()
            if tag in PARAGRAPH and self.lines and self.lines[-1] != "":
                self.lines.append("")
        self.stack.append((tag, skip, quote))
        if tag in ("ul", "ol"):
            self.lists.append([tag, 0])
        if tag == "li" and not self.skipping:
            kind = self.lists[-1] if self.lists else ["ul", 0]
            kind[1] += 1
            self.cur = f"{kind[1]}. " if kind[0] == "ol" else "- "
            self.cur_depth = self.depth

    def handle_endtag(self, tag: str) -> None:
        if self.stopped or tag in VOID:
            return
        if not any(t == tag for t, _, _ in self.stack):
            return
        was_skipping = self.skipping
        while self.stack:
            open_tag, _, quote = self.stack.pop()
            if open_tag in ("ul", "ol") and self.lists:
                self.lists.pop()
            if open_tag == tag:
                break
        if not was_skipping and (tag in BLOCK or tag == "blockquote"):
            self._block()
            if tag in PARAGRAPH:
                self.lines.append("")

    def handle_data(self, data: str) -> None:
        if self.skipping:
            return
        text = re.sub(r"[ \t\r\n\f\v]+", " ", data.replace("\xa0", " "))
        if not text.strip() and not self.cur:
            return
        if not self.cur.strip():
            self.cur_depth = self.depth
            text = text.lstrip() if not self.cur else text
        self.cur += text

    def result(self) -> str:
        self._block()
        return "\n".join(self.lines)


def html_to_text(html: str) -> tuple[str, bool]:
    parser = _HtmlToText()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        pass
    return parser.result(), parser.dropped_signature


LIST_ITEM = re.compile(r"^\s*([-*•]|\d+[.)]|[ivxIVX]{1,4}[.)]|[a-zA-Z][.)])\s")
DEFAULT_WIDTH = 76  # Gmail's plain-text wrap, used when a message has too few wrapped lines to measure


def _wrap_width(lines: list[str]) -> int:
    """Estimate the width a client hard-wrapped at, from lines that run on into the next."""
    widths = [
        len(line) for line, nxt in zip(lines, lines[1:])
        if 50 <= len(line) <= 80 and nxt.strip() and not line.startswith(">")
        and not nxt.startswith(">") and not LIST_ITEM.match(nxt)
    ]
    return max(widths) if len(widths) >= 2 else DEFAULT_WIDTH


CONTINUATION_END = re.compile(
    r"(,|\b(and|or|but|the|of|to|a|an|in|for|with|at|on|by|from|as|that|which|is|are|was|"
    r"be|my|our|your|their|its|this|these|more|than|so|if|when|where|while|into|about|led|"
    r"have|has|had|can|will|would|could|should|we|i|you|they|it|not|also|just|very))$",
    re.IGNORECASE,
)


def _continues(prev: str, line: str) -> bool:
    """A long line that stops mid-sentence and runs on into the next line."""
    tail = prev.rstrip()
    if not tail or tail[-1] in ".!?:;)\"'":
        return False
    return line.lstrip()[:1].islower() or bool(CONTINUATION_END.search(tail))


def unwrap(text: str) -> str:
    """Join lines that a client's plain-text part hard-wrapped (Gmail wraps at about 76).

    A line is joined to the next when the next line's first word would not have fitted
    within the message's own wrap width, so short deliberate line breaks survive.
    """
    lines = text.split("\n")
    width = _wrap_width(lines)
    out: list[str] = []
    physical = 0  # length of the last source line appended, before any joining
    for line in lines:
        if out:
            prev = out[-1]
            if (prev.strip() and line.strip() and not prev.startswith(">")
                    and not line.startswith(">") and not LIST_ITEM.match(line)
                    and physical >= width - 20
                    and (physical + 1 + len(line.split()[0]) > width or _continues(prev, line))):
                out[-1] = prev.rstrip() + " " + line.strip()
                physical = len(line)
                continue
        out.append(line)
        physical = len(line)
    return "\n".join(out)


def unflow(text: str) -> str:
    """Decode RFC 3676 format=flowed: a trailing space marks a soft line break."""
    out: list[str] = []
    for line in text.split("\n"):
        if out and out[-1].endswith(" ") and out[-1].strip() != "--":
            out[-1] = out[-1] + line
        else:
            out.append(line)
    return "\n".join(out)


ATTRIBUTION = re.compile(
    r"^(On|Le|Am|El|Il|Op|Em|Den|Dne)\b.{0,300}?\b(wrote|a écrit|schrieb|escribió|ha scritto|"
    r"schreef|escreveu|skrev|napsal)\s*:?\s*$",
    re.IGNORECASE,
)
FORWARD_MARKERS = (
    re.compile(r"^-{3,}\s*Forwarded message\s*-{3,}\s*$", re.IGNORECASE),
    re.compile(r"^Begin forwarded message:\s*$", re.IGNORECASE),
    re.compile(r"^-{3,}\s*(Original|Forwarded) Message\s*-{3,}\s*$", re.IGNORECASE),
)
OUTLOOK_FROM = re.compile(r"^\*?(From|De|Von|Van):\*?\s+\S")
OUTLOOK_NEXT = re.compile(r"^\*?(Sent|Date|Envoyé|Gesendet|Verzonden|To):\*?\s")
SEPARATOR = re.compile(r"^_{10,}\s*$")
SIG_DELIMITER = re.compile(r"^--\s?$")
MOBILE_FOOTER = re.compile(
    r"^(Sent from my (iPhone|iPad|Android|mobile|phone|Galaxy|Samsung).*|Sent from (Gmail|Outlook|Mail|Yahoo Mail)( for \w+| Mobile)?.*"
    r"|Get Outlook for (iOS|Android).*|Sent via .*mobile.*|Sent with Superhuman.*|Sent from Superhuman.*)$",
    re.IGNORECASE,
)


def _unquoted(line: str) -> str:
    return line.lstrip("> ").strip() if line.startswith(">") else line.strip()


def _attribution_at(lines: list[str], i: int) -> int:
    """Return how many lines the attribution starting at i spans (0 if none)."""
    if not lines[i].strip() or lines[i].startswith(">"):
        return 0
    if ATTRIBUTION.match(lines[i].strip()):
        return 1
    for span in (2, 3):
        if i + span <= len(lines):
            joined = " ".join(l.strip() for l in lines[i:i + span])
            if lines[i].strip().lower().startswith(("on ", "le ", "am ", "el ")) and ATTRIBUTION.match(joined):
                return span
    return 0


def _history_start(lines: list[str]) -> tuple[int | None, str | None]:
    """Index where quoted or forwarded history begins, and what kind of marker it is."""
    for i, line in enumerate(lines):
        stripped = line.strip()
        if line.startswith(">"):
            continue
        for marker in FORWARD_MARKERS:
            if marker.match(stripped):
                kind = "forward" if "forward" in stripped.lower() else "original"
                return i, kind
        if _attribution_at(lines, i):
            return i, "attribution"
        if OUTLOOK_FROM.match(stripped):
            window = [l.strip() for l in lines[i + 1:i + 6]]
            if any(OUTLOOK_NEXT.match(w) for w in window):
                start = i - 1 if i > 0 and SEPARATOR.match(lines[i - 1].strip()) else i
                return start, "outlook_header"
        if SEPARATOR.match(stripped):
            window = [l.strip() for l in lines[i + 1:i + 4]]
            if any(OUTLOOK_FROM.match(w) for w in window):
                return i, "outlook_header"
    return None, None


DISCLAIMER = re.compile(
    r"(confidential|registered (in|office)|company (no|number)|intended (only )?for|"
    r"caution: this|external email|privileged|disclaimer|virus|unsubscribe|"
    r"please consider the environment|this e-?mail and any)",
    re.IGNORECASE,
)


def _is_inline(lines: list[str], start: int) -> bool:
    """True when the writer typed answers between quoted lines after `start`.

    An answer sandwiched between quoted lines is inline. Text after the last quoted line
    counts only when the quote above it is a fragment rather than whole history (no
    nested attribution), because mail servers append disclaimers below quoted history.
    """
    blocks: list[tuple[str, list[str]]] = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            continue
        kind = "q" if line.startswith(">") else "u"
        if kind == "u":
            if _attribution_at([line], 0) or MOBILE_FOOTER.match(stripped) or DISCLAIMER.search(stripped):
                continue
            if any(m.match(stripped) for m in FORWARD_MARKERS) or OUTLOOK_FROM.match(stripped):
                return False
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(line)
        else:
            blocks.append((kind, [line]))
    kinds = [k for k, _ in blocks]
    if "q" not in kinds:
        return False
    first_q = kinds.index("q")
    for i in range(first_q + 1, len(kinds) - 1):
        if kinds[i] == "u" and "q" in kinds[i + 1:]:
            return True
    if kinds[-1] == "u" and len(kinds) > first_q + 1:
        quoted_lines = [l for k, ls in blocks if k == "q" for l in ls]
        nested_history = any(
            ATTRIBUTION.match(_unquoted(l)) or OUTLOOK_FROM.match(_unquoted(l))
            or l.replace(" ", "").startswith(">>")
            for l in quoted_lines
        )
        return not nested_history
    return False


def _tidy(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        line = line.rstrip()
        if not line.strip():
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(line)
    while out and out[-1] == "":
        out.pop()
    while out and out[0] == "":
        out.pop(0)
    return out


def clean_body(text: str) -> tuple[str, dict]:
    """Strip quoted history, forwarded content, signature delimiters and mobile footers."""
    text = ZERO_WIDTH.sub("", text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " "))
    lines = text.split("\n")
    original = list(lines)
    flags: dict = {}

    start, kind = _history_start(lines)
    if start is not None:
        flags["history"] = kind
        flags["history_text"] = "\n".join(_tidy(lines[start:]))[:20000]
        if kind == "forward":
            flags["forwarded"] = True
            lines = lines[:start]
        elif kind == "attribution" and _is_inline(lines, start + _attribution_at(lines, start)):
            flags["inline_reply"] = True
            span = _attribution_at(lines, start)
            body = lines[:start] + lines[start + span:]
            last_own = max(i for i, l in enumerate(body) if l.strip() and not l.startswith(">"))
            lines = body[:last_own + 1]
        else:
            lines = lines[:start]
    else:
        quoted = [i for i, l in enumerate(lines) if l.startswith(">")]
        if quoted:
            if _is_inline(lines, quoted[0]):
                flags["inline_reply"] = True
                last_own = max(i for i, l in enumerate(lines) if l.strip() and not l.startswith(">"))
                lines = lines[:last_own + 1]
            else:
                flags["history"] = "quoted"
                flags["history_text"] = "\n".join(_tidy(lines[quoted[0]:]))[:20000]
                lines = lines[:quoted[0]]

    # Signature delimiter: only near the end, so a "--" used as a divider survives.
    for i in range(len(lines) - 1, max(-1, len(lines) - 16), -1):
        if SIG_DELIMITER.match(lines[i]) and not lines[i].startswith(">"):
            flags["signature_delimiter"] = True
            lines = lines[:i]
            break

    kept = []
    for line in lines:
        if MOBILE_FOOTER.match(line.strip()):
            flags["mobile_footer"] = True
            continue
        kept.append(line)
    body = "\n".join(_tidy(kept))
    if not body and original and flags.get("history") in ("attribution", "quoted"):
        # Bottom-posted reply: the writer's text sits below the quoted history.
        tail: list[str] = []
        for line in reversed(original):
            if line.startswith(">"):
                break
            tail.insert(0, line)
        tail = [l for l in tail if not DISCLAIMER.search(l) and not MOBILE_FOOTER.match(l.strip())
                and not _attribution_at([l], 0)]
        bottom = "\n".join(_tidy(tail))
        if bottom:
            flags["bottom_post"] = True
            body = bottom
    if not body and flags.get("history") == "quoted":
        # Text typed inside the quote block: take depth-1 lines up to the nested history.
        typed: list[str] = []
        for line in original:
            if not line.startswith(">"):
                if typed:
                    typed.append("")
                continue
            if line.startswith("> >") or line.startswith(">>"):
                break
            inner = line[1:].lstrip(" ") if line.startswith("> ") or line == ">" else line[1:]
            if _attribution_at([inner], 0) or any(m.match(inner.strip()) for m in FORWARD_MARKERS):
                break
            typed.append(inner)
        recovered = "\n".join(_tidy(typed))
        if recovered:
            flags["text_in_quote"] = True
            body = recovered
    return body, flags


def render(plain: str | None, html: str | None, flowed: bool = False) -> tuple[str, dict]:
    """Choose the best text rendering of a message: HTML first, plain text as fallback."""
    flags: dict = {}
    if html:
        text, dropped_signature = html_to_text(html)
        if text.strip():
            flags["source"] = "html"
            if dropped_signature:
                flags["gmail_signature"] = True
            return text, flags
    if plain:
        text = plain.replace("\r\n", "\n")
        if flowed:
            text = unflow(text)
        text = unwrap(text)
        flags["source"] = "plain"
        return text, flags
    return "", {"source": "none"}
