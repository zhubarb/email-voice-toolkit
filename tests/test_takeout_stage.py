"""Exercise the bounded Takeout path with synthetic correspondence."""

from datetime import date
from email.message import EmailMessage
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from email_voice.mbox import READ_CHUNK, iter_bounded_messages
from email_voice.takeout_stage import stage_takeout


ME = "me@example.com"
OTHER = "other@example.com"
ENVELOPE = b"From test Mon Jan 01 12:00:00 +0000 2026\n"


def message(name, sender, sent_date, subject, body, *, parent=None, labels=None):
    mail = EmailMessage()
    mail["Message-ID"] = f"<{name}@example.com>"
    mail["From"] = sender
    mail["To"] = OTHER if sender == ME else ME
    mail["Date"] = f"{sent_date} 12:00:00 +0000"
    mail["Subject"] = subject
    mail["X-GM-THRID"] = "test-thread"
    mail["X-Gmail-Labels"] = labels or ("Sent" if sender == ME else "Inbox")
    if parent:
        mail["In-Reply-To"] = f"<{parent}@example.com>"
    mail.set_content(body)
    return ENVELOPE + mail.as_bytes() + b"\n"


class TakeoutStageTest(unittest.TestCase):
    def test_recent_candidates_with_older_parents_and_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = root / "takeout-001.zip"
            with zipfile.ZipFile(settings, "w") as archive:
                archive.writestr("Takeout/Mail/User Settings/Filters.json", "{}")
            mailbox = root / "takeout-002.zip"
            with zipfile.ZipFile(mailbox, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("Takeout/Mail/All mail.mbox", b"".join([
                    message("parent", OTHER, "31 Dec 2025", "Workshop", "Could we talk on Friday?"),
                    message("reply", ME, "02 Jan 2026", "Re: Workshop", "Friday works.", parent="parent"),
                    message("chaser", ME, "03 Jan 2026", "Re: Workshop", "Just checking this reached you.", parent="reply"),
                    message("new", OTHER, "04 Jan 2026", "Re: Workshop", "Can we do Monday instead?", parent="reply"),
                    message("branch", ME, "05 Jan 2026", "Re: Workshop", "Did you see this?", parent="reply"),
                    message("missing", ME, "06 Jan 2026", "Re: Another thread", "Thanks for the note.", parent="gone"),
                    message("first", ME, "07 Jan 2026", "A new thread", "Would you be free next month?"),
                    message("spam", ME, "08 Jan 2026", "Ignored", "Example spam", labels="Sent,Spam"),
                    message("duplicate", ME, "09 Jan 2026", "Different subject", "Would you be free next month?"),
                    message("quote", ME, "10 Jan 2026", "Re: Workshop", "> Could we do Monday?\n> Jo", parent="new"),
                    message("after-quote", ME, "11 Jan 2026", "Re: Workshop", "Just following up.", parent="quote"),
                    message("late", ME, "01 Feb 2026", "Later", "Outside the range."),
                ]))
            output = root / "staged"
            report = stage_takeout([settings, mailbox], output, addresses=[ME], self_addresses=[],
                                   since=date(2026, 1, 1), before=date(2026, 2, 1), message_limit=128 * 1024)
            rows = [json.loads(line) for line in (output / "candidates.jsonl").read_text().splitlines()]
            self.assertEqual(report["candidates_by_type"], {"opener": 1, "reply": 1, "follow_up": 1})
            self.assertEqual(report["counts"]["missing_reply_parent"], 1)
            self.assertEqual(report["counts"]["follow_up_with_intervening_incoming"], 1)
            self.assertEqual(report["counts"]["duplicate_sent_bodies"], 1)
            self.assertEqual(report["counts"]["quote_only_sent"], 1)
            self.assertEqual(report["counts"]["empty_or_unavailable_parent_body"], 1)
            self.assertEqual(rows[0]["incoming"], "Could we talk on Friday?\n")
            self.assertEqual(rows[0]["incoming_format"], "text/plain")
            self.assertEqual(rows[1]["previous_sent"], "Friday works.")
            self.assertIsNone(rows[1]["incoming"])
            self.assertTrue(all(row["intent"] is None for row in rows))
            self.assertEqual((output / "candidates.jsonl").stat().st_mode & 0o777, 0o600)

    def test_oversized_line_cannot_create_a_false_message_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.mbox"
            headers = b"Subject: Huge attachment\n\n"
            # The envelope-like bytes start at a read-chunk boundary, still inside the attachment line.
            huge = ENVELOPE + headers + b"x" * READ_CHUNK + ENVELOPE + b"\n"
            normal = message("normal", ME, "02 Jan 2026", "Normal", "A normal body.")
            path.write_bytes(huge + normal)
            records = list(iter_bounded_messages([path], 4096))
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0][2], b"Subject: Huge attachment\n")
            selected = {loc for loc, _, _ in records}
            bounded = list(iter_bounded_messages([path], 4096, selected=selected))
            self.assertIsNone(bounded[0][2])
            self.assertIn(b"A normal body.", bounded[1][2])
