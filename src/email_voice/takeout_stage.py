"""Stage recent Gmail examples locally with a bounded, two-pass mailbox scan."""

from collections import Counter
from contextlib import closing
from datetime import datetime, time, timezone
from email import policy
from email.errors import MessageError
from email.parser import BytesHeaderParser
from email.utils import parseaddr
from hashlib import sha256
import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from . import automation
from .mbox import iter_bounded_messages, source_files
from .parse import _parse_date, header_text, message_ids, parse_labels, parse_message
from .storage import digest, write_private
from .text import clean_body, render
from .threads import FORWARD_SUBJECT, REPLY_SUBJECT

SKIP_LABELS = {"draft", "drafts", "chat", "chats", "trash", "bin", "spam"}
SENT_LABELS = {"sent", "sent mail", "sent messages"}
PARSE_ERRORS = (ValueError, OverflowError, LookupError, MessageError, csv.Error)
HEADER_LIMIT = 256 * 1024


def index_headers(db, files, start, end, own_addresses, counts):
    db.executescript("""
        CREATE TABLE mail (
            location TEXT PRIMARY KEY, id TEXT UNIQUE, stamp REAL, thread_key TEXT,
            own INTEGER, target INTEGER, parent TEXT, parent_source TEXT,
            ambiguous INTEGER, expects_parent INTEGER, forward INTEGER
        );
        CREATE INDEX mail_thread ON mail(thread_key, stamp);
        CREATE INDEX mail_target ON mail(target);
    """)
    parser = BytesHeaderParser(policy=policy.compat32)
    for location, envelope, raw in iter_bounded_messages(files, HEADER_LIMIT):
        counts["messages_scanned"] += 1
        if raw is None:
            counts["oversized_headers"] += 1
            continue
        try:
            header = parser.parsebytes(raw)
            labels = {label.casefold() for label in parse_labels(header_text(header, "X-Gmail-Labels"))}
            if labels & SKIP_LABELS:
                counts["excluded_labels"] += 1
                continue
            sender = parseaddr(header_text(header, "From"))[1].lower()
            own = bool(labels & SENT_LABELS) or sender in own_addresses
            date = _parse_date(header, envelope)
            stamp = date.timestamp() if date else None
            if own and stamp is None:
                counts["undated_sent"] += 1
            target = own and stamp is not None and start <= stamp < end
            ids = message_ids(header_text(header, "Message-ID"))
            reply_to = list(dict.fromkeys(message_ids(header_text(header, "In-Reply-To"))))
            refs = message_ids(header_text(header, "References"))
            parent_ids = reply_to or refs[-1:]
            parent_source = "in_reply_to" if reply_to else "references" if refs else None
            gmail_thread = header_text(header, "X-GM-THRID")
            root = (refs or reply_to or ids or [location])[0]
            thread_key = f"gmail:{gmail_thread}" if gmail_thread else f"rfc:{root}"
            subject = header_text(header, "Subject")
        except PARSE_ERRORS:
            counts["malformed_headers"] += 1
            continue
        inserted = db.execute("INSERT OR IGNORE INTO mail VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            location, ids[0] if ids else None, stamp, thread_key, own, target,
            parent_ids[0] if parent_ids else None, parent_source, len(reply_to) > 1,
            bool(REPLY_SUBJECT.match(subject)), bool(FORWARD_SUBJECT.match(subject)),
        )).rowcount
        if not inserted:
            counts["duplicate_message_ids"] += 1
    db.commit()


def select_candidates(db, counts):
    selected = []
    for row in db.execute("""
        SELECT s.*, p.location AS parent_location, p.stamp AS parent_stamp, p.own AS parent_own,
               p.thread_key AS parent_thread
        FROM mail s LEFT JOIN mail p ON p.id = s.parent
        WHERE s.target = 1 ORDER BY s.stamp, s.location
    """):
        counts["sent_in_window"] += 1
        if row["forward"]:
            counts["forward_excluded"] += 1
        elif row["ambiguous"]:
            counts["ambiguous_reply_parent"] += 1
        elif row["parent"] is None and not row["expects_parent"]:
            selected.append((row, "opener"))
        elif row["parent_location"] is None or row["parent_stamp"] is None:
            counts["missing_reply_parent"] += 1
        elif row["parent_stamp"] >= row["stamp"]:
            counts["reply_parent_not_earlier"] += 1
        elif row["parent_own"]:
            intervening = db.execute("""
                SELECT 1 FROM mail WHERE thread_key IN (?, ?) AND own = 0 AND stamp > ? AND stamp < ? LIMIT 1
            """, (row["thread_key"], row["parent_thread"], row["parent_stamp"], row["stamp"])).fetchone()
            if intervening:
                counts["follow_up_with_intervening_incoming"] += 1
            else:
                selected.append((row, "follow_up"))
        else:
            selected.append((row, "reply"))
    return selected


def decode_selected(db, files, selected, cap, self_addresses, counts):
    targets = {row["location"] for row, _ in selected}
    parents = {row["parent_location"] for row, _ in selected if row["parent_location"]}
    db.execute("CREATE TABLE bodies (location TEXT PRIMARY KEY, author TEXT, parent_text TEXT, parent_format TEXT)")
    for location, envelope, raw in iter_bounded_messages(files, cap, selected=targets | parents):
        if raw is None:
            counts["oversized_selected_messages"] += 1
            continue
        try:
            msg = parse_message(location, envelope, raw)
            rendered, _ = render(msg.plain, msg.html, msg.plain_flowed)
            body, flags = clean_body(rendered)
            if flags.get("inline_reply"):
                body = "\n".join(line for line in body.splitlines() if not line.startswith(">"))
        except PARSE_ERRORS:
            counts["malformed_selected_messages"] += 1
            continue

        author = None
        if location in targets:
            msg.own = True
            if automation.classify(msg):
                counts["automated_sent"] += 1
            elif not set(msg.to + msg.cc + msg.bcc) - self_addresses:
                counts["no_external_recipient"] += 1
            elif flags.get("forwarded"):
                counts["forward_excluded"] += 1
            elif flags.get("text_in_quote"):
                counts["quote_only_sent"] += 1
            elif body.strip():
                author = json.dumps({"subject": msg.subject, "to": msg.to, "output": body.strip()}, ensure_ascii=False)
            else:
                counts["empty_sent_body"] += 1
        parent_text = parent_format = None
        if location in parents:
            if msg.plain and msg.plain.strip():
                parent_text, parent_format = msg.plain, "text/plain"
            elif rendered.strip():
                parent_text, parent_format = rendered, "html_rendered"
            # For a sent parent we need just the words authored in that message.
            if (body.strip() and not flags.get("text_in_quote")
                    and db.execute("SELECT own FROM mail WHERE location=?", (location,)).fetchone()[0]):
                parent_text, parent_format = body.strip(), "authored_text"
        db.execute("INSERT INTO bodies VALUES (?, ?, ?, ?)", (location, author, parent_text, parent_format))
    db.commit()


def write_candidates(db, selected, path, counts):
    seen_outputs = set()
    types = Counter()
    with path.open("x", encoding="utf-8") as stream:
        for row, kind in selected:
            source = db.execute("SELECT author FROM bodies WHERE location=?", (row["location"],)).fetchone()
            if source is None or source["author"] is None:
                continue
            previous = db.execute("SELECT parent_text, parent_format FROM bodies WHERE location=?",
                                  (row["parent_location"],)).fetchone()
            if kind != "opener" and (previous is None or not previous["parent_text"]):
                counts["empty_or_unavailable_parent_body"] += 1
                continue
            if kind == "follow_up" and previous["parent_format"] != "authored_text":
                counts["empty_or_unavailable_parent_body"] += 1
                continue
            payload = json.loads(source["author"])
            normalized = " ".join(payload["output"].casefold().split())
            fingerprint = (kind, sha256(normalized.encode()).hexdigest())
            if fingerprint in seen_outputs:
                counts["duplicate_sent_bodies"] += 1
                continue
            seen_outputs.add(fingerprint)
            identity = sha256(
                ((row["id"] or row["location"]) + "\n" + payload["output"]).encode("utf-8")
            ).hexdigest()[:20]
            payload.update({
                "id": identity, "message_id": row["id"], "source": row["location"], "thread_key": row["thread_key"],
                "sent_at": datetime.fromtimestamp(row["stamp"], timezone.utc).isoformat(),
                "message_type": kind, "parent_message_id": row["parent"], "parent_source": row["parent_source"],
                "incoming": previous["parent_text"] if kind == "reply" else None,
                "incoming_format": previous["parent_format"] if kind == "reply" else None,
                "previous_sent": previous["parent_text"] if kind == "follow_up" else None,
                "intent": None,
            })
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            types[kind] += 1
    return types


def stage_takeout(sources, output, *, addresses, self_addresses, since, before, message_limit):
    files = list(dict.fromkeys(path.resolve() for path in source_files(sources)))
    if not files or any(not path.name.lower().endswith((".mbox", ".zip", ".tgz", ".tar.gz")) for path in files):
        raise ValueError("Supply completed Takeout archives or .mbox files")
    if since >= before or message_limit <= 0:
        raise ValueError("Expected since < before and a positive per-message limit")
    start, end = (datetime.combine(day, time.min, tzinfo=timezone.utc).timestamp() for day in (since, before))
    own = {address.lower() for address in addresses}
    internal = own | {address.lower() for address in self_addresses}
    output = output.expanduser()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    original_stats = [path.stat() for path in files]
    counts = Counter()
    with TemporaryDirectory(prefix=".takeout-stage-", dir=output.parent) as work:
        work = Path(work)
        with closing(sqlite3.connect(work / "mail.sqlite")) as db:
            db.row_factory = sqlite3.Row
            index_headers(db, files, start, end, own, counts)
            if not counts["messages_scanned"]:
                raise ValueError("No mbox messages found in the supplied files")
            selected = select_candidates(db, counts)
            print(f"Scanned {counts['messages_scanned']:,} messages. Decoding {len(selected):,} candidates and their parents.",
                  flush=True)
            decode_selected(db, files, selected, message_limit, internal, counts)
            folder = work / "result"
            folder.mkdir(mode=0o700)
            candidate_file = folder / "candidates.jsonl"
            types = write_candidates(db, selected, candidate_file, counts)
            candidate_file.chmod(0o600)
        report = {
            "since_inclusive_utc": since.isoformat(), "before_exclusive_utc": before.isoformat(),
            "max_message_bytes": message_limit, "counts": counts, "candidates_by_type": types,
            "candidate_sha256": digest(candidate_file),
            "sources": [{"path": str(path), "bytes": stat.st_size, "sha256": digest(path)}
                        for path, stat in zip(files, original_stats)],
        }
        for path, initial in zip(files, original_stats):
            final = path.stat()
            if (final.st_size, final.st_mtime_ns, final.st_ino) != (initial.st_size, initial.st_mtime_ns, initial.st_ino):
                raise ValueError(f"Source changed during indexing: {path.name}")
        write_private(folder / "stage_report.json", report)
        folder.rename(output)
    return report
