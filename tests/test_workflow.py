"""Exercise a private end-to-end export and ballot with invented correspondence."""

from collections import Counter
from datetime import date
from email.message import EmailMessage
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from email_voice.annotations import audit_annotations, make_packets
from email_voice.dedupe import group_templates
from email_voice.evaluation import ballot, freeze, score
from email_voice.export import allocate, export_sft, make_examples
from email_voice.privacy import credentialed_target, mask_packet
from email_voice.storage import digest, rows, write_private, write_rows
from email_voice.takeout_stage import stage_takeout

ME, OTHER = "alex@example.test", "jo@example.test"
ENVELOPE = b"From example Sun Jan 04 13:00:00 +0000 2026\n"


def mail(number, sender, body, *, parent=None, thread=None):
    draft = EmailMessage()
    draft["Message-ID"] = f"<{number}@example.test>"
    draft["From"] = sender
    draft["To"] = OTHER if sender == ME else ME
    draft["Date"] = "Sun, 04 Jan 2026 12:00:00 +0000" if sender == OTHER else "Mon, 05 Jan 2026 12:00:00 +0000"
    draft["Subject"] = f"Workshop {number}" if parent is None else f"Re: Workshop {parent}"
    draft["X-GM-THRID"] = str(thread if thread is not None else number)
    draft["X-Gmail-Labels"] = "Sent" if sender == ME else "Inbox"
    if parent is not None:
        draft["In-Reply-To"] = f"<{parent}@example.test>"
    draft.set_content(body)
    return ENVELOPE + draft.as_bytes() + b"\n"


def synthetic_export(root, extra=()):
    archive = root / "mail.zip"
    inbox = []
    for i, topic in enumerate(("design", "maths", "science", "art", "chemistry", "physics",
                               "languages", "history", "computing", "biology", "music", "theatre")):
        if i % 2:
            inbox.append(mail(i + 100, OTHER, f"Could we meet to plan workshop {i}?\n\n"
                              "On Fri, 2 Jan 2026, Alex <alex@example.test> wrote:\n> Older note.\n", thread=i))
            inbox.append(mail(i, ME, f"Thursday works for the {topic} workshop.", parent=i + 100, thread=i))
        else:
            inbox.append(mail(i, ME, f"Could we arrange the {topic} workshop?"))
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("Takeout/Mail/All mail.mbox", b"".join([*inbox, *extra]))
    stage = root / "staged"
    result = stage_takeout([archive], stage, addresses=[ME], self_addresses=[],
                           since=date(2026, 1, 1), before=date(2026, 2, 1), message_limit=1024**2)
    candidates = stage / "candidates.jsonl"
    packets = root / "packets"
    make_packets(candidates, packets, None)
    annotations = root / "annotations.jsonl"
    write_rows(annotations, [{"id": row["id"], "status": "use", "intent": "Arrange a workshop time.",
                             "evidence": [row["sent_note"]]}
                             for row in rows(packets / "packets.jsonl")])
    bundle = root / "bundle"
    report = export_sft(candidates, packets, annotations, bundle, "Qwen/Qwen3-8B", 0.25, 0.25, 19)
    return result, report, bundle, candidates, packets, annotations


class WorkflowTest(unittest.TestCase):
    def test_synthetic_zip_annotation_split_and_blind_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged, report, bundle, *_ = synthetic_export(root)
            self.assertEqual(staged["candidates_by_type"], {"reply": 6, "opener": 6})
            self.assertEqual(report["counts"], {"train": 6, "validation": 3, "test": 3})
            self.assertEqual(set(json.loads((bundle / "dataset_info.json").read_text())),
                             {"email_train", "email_validation"})
            for name in ("train.json", "validation.json", "sealed-test.json"):
                for row in json.loads((bundle / name).read_text()):
                    fields = json.loads(row["input"])
                    if fields["message_type"] == "reply":
                        self.assertIn("Could we meet", fields["incoming"])
                        self.assertNotIn("Older note", fields["incoming"])
                    else:
                        self.assertIsNone(fields["incoming"])
                        self.assertTrue(row["output"].startswith("Subject: "))
            freeze(bundle, root / "sample", "validation", 2, 16)
            sample = root / "sample/samples.json"
            source = json.loads(sample.read_text())
            self.assertNotIn("output", source["cases"][0])
            val = json.loads((bundle / "validation.json").read_text())
            for case in source["cases"]:
                row = val[case["index"]]
                self.assertEqual(case["prompt"], row["instruction"] + "\n" + row["input"])
            with self.assertRaisesRegex(ValueError, "--confirm-final-test"):
                freeze(bundle, root / "test-sample", "test", 1, 16)
            freeze(bundle, root / "test-sample", "test", 1, 16, confirm_final_test=True)
            ports = []
            for i in range(2):
                port = root / f"run-{i}"
                port.mkdir()
                ports.append(port)
                write_private(port / "run.json", {
                    "samples_sha256": digest(sample), "generation": source["generation"],
                    "snapshot": f"/example/checkpoint-{i}", "adapter": None,
                })
                for case in source["cases"]:
                    write_private(port / f"{case['id']}.json",
                                  {"case": case["id"], "draft": f"Let's schedule <{i}>."})
            result = root / "ballot"
            self.assertEqual(ballot(bundle, sample, ports, result), 2)
            page = (result / "review.html").read_text()
            self.assertIn("&lt;0&gt;", page)
            self.assertNotIn("/example/checkpoint", page)
            key = json.loads((result / "review-key.json").read_text())
            ratings = root / "ratings.json"
            rating = {"rating": "Send unchanged", "voice": "Sounds like me", "factual_or_intent_error": False}
            ratings_data = {"review_id": key["review_id"], "ratings": [
                {"case": r["id"], "A": rating} for r in source["cases"]
            ]}
            write_private(ratings, ratings_data)
            review_key = result / "review-key.json"
            with self.assertRaisesRegex(ValueError, "ballot is incomplete"):
                score(review_key, ratings)
            partial = score(review_key, ratings, allow_partial=True)
            self.assertEqual(sum(arm["rated"] for arm in partial), 2)
            self.assertEqual([arm["expected"] for arm in partial], [2, 2])
            for case in ratings_data["ratings"]:
                case["B"] = rating
            write_private(ratings, ratings_data)
            self.assertEqual([arm["ratings"]["Send unchanged"] for arm in score(review_key, ratings)], [2, 2])

    def test_labels_require_exact_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, candidates, packets, labels = synthetic_export(root)
            entries = rows(labels)
            entries[0]["evidence"] = ["Invented quote"]
            write_rows(labels, entries)
            with self.assertRaisesRegex(ValueError, "Evidence"):
                audit_annotations(candidates, packets, labels)

    def test_expansion_preserves_held_out_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline"
            expanded = root / "expanded"
            baseline.mkdir()
            expanded.mkdir()
            _, original, bundle, candidates, *_ = synthetic_export(baseline)
            validation_case = next(row for row in rows(candidates) if row["id"] == original["ids"]["validation"][0])
            test_case = next(row for row in rows(candidates) if row["id"] == original["ids"]["test"][0])
            independent = mail(500, ME, "Could you check the venue booking with the front desk?")
            related = mail(501, ME, "Can we borrow some extra chairs?",
                           thread=validation_case["thread_key"].removeprefix("gmail:"))
            _, _, _, candidates, packets, labels = synthetic_export(expanded, (independent, related))
            updated = root / "updated"
            pin = bundle / "export-report.json"
            report = export_sft(candidates, packets, labels, updated, "Qwen/Qwen3-14B", 0.25, 0.25, 29,
                                pin_splits=pin)
            for split, filename in (("validation", "validation.json"), ("test", "sealed-test.json")):
                self.assertEqual(report["ids"][split], original["ids"][split])
                self.assertEqual((updated / filename).read_bytes(), (bundle / filename).read_bytes())
            self.assertEqual(report["counts"]["train"], original["counts"]["train"] + 1)
            self.assertEqual(report["withheld"]["new_case_related_to_pinned_evaluation"], 1)
            entries = rows(candidates)
            bridge = next(row for row in entries if row["output"] == "Can we borrow some extra chairs?")
            bridge["parent_message_id"] = test_case["message_id"]
            write_rows(candidates, entries)
            packets = root / "conflicting-packets"
            make_packets(candidates, packets, None)
            with self.assertRaisesRegex(ValueError, "joins two pinned splits"):
                export_sft(candidates, packets, labels, root / "conflicted", "Qwen/Qwen3-14B",
                           0.25, 0.25, 29, pin_splits=pin)
            annotations = rows(labels)
            next(row for row in annotations if row["id"] == validation_case["id"])["intent"] = "Different intent."
            write_rows(labels, annotations)
            with self.assertRaisesRegex(ValueError, "pinned validation row changed"):
                export_sft(candidates, packets, labels, root / "changed", "Qwen/Qwen3-14B",
                           0.25, 0.25, 29, pin_splits=pin)

    def test_fresh_splits_do_not_prioritize_large_threads(self):
        examples = []
        for thread, size in enumerate([20, 12, 9, 7, 5] + [1] * 150):
            for _ in range(size):
                count = len(examples)
                identifier = str(count)
                words = f"{chr(97 + count // 26)}{chr(97 + count % 26)} reminder"
                examples.append({"id": identifier, "thread_key": str(thread), "message_id": identifier,
                                 "parent_id": None, "body": words, "large": size > 1})
        totals, large = Counter(), Counter()
        for seed in range(100):
            for split, records in allocate(examples, 0.15, 0.15, seed).items():
                totals[split] += len(records)
                large[split] += sum(row["large"] for row in records)
        for split in totals:
            self.assertLess(0.1, large[split] / totals[split], split)
            self.assertLess(large[split] / totals[split], 0.45, split)

    def test_short_templates_group_alternate_greetings_and_dates(self):
        templates = group_templates([
            ("one", "Hi Alex,\nPlease send the signed form by 11/03."),
            ("two", "Dear Jo,\nPlease send the signed form by 12/05."),
            ("three", "Dear Jo,\nI just sent the signed form to you."),
        ])
        self.assertEqual(templates["one"], templates["two"])
        self.assertNotIn("three", templates)

    def test_packets_mask_credentials_and_sft_excludes_credentialed_targets(self):
        sensitive = (
            "https://zoom.us/j/100?pwd=secret-value",
            "https://files.example.test/item?X-Amz-Signature=other-secret",
            "https://files.example.test/item?sig=azure-secret",
            "https://accounts.example.test/reset/long-secret",
            "https://docs.google.com/document/d/private",
            "Passcode: 482913",
            "Door PIN 4471",
            "The wifi password is a secret",
            "-----BEGIN PRIVATE KEY-----\nkey-content\n-----END PRIVATE KEY-----",
        )
        for line in sensitive:
            with self.subTest(value=line):
                self.assertTrue(credentialed_target(line))
                self.assertIn(mask_packet(line), ("[link]", "[credential omitted]"))
        base = {"id": "reply", "message_type": "reply", "thread_key": "thread",
                "message_id": "reply", "parent_message_id": "incoming",
                "incoming": "Can we meet at noon?\n\nhttps://example.test/public\n\n" + sensitive[0],
                "subject": "Meeting", "intent": "Confirm noon.", "output": "Yes, noon works for me."}
        secret_in_subject = {**base, "id": "opener", "message_type": "opener", "subject": sensitive[0]}
        secret_in_target = {**base, "id": "other", "output": "See here:\n" + sensitive[1]}
        withheld = Counter()
        [example] = make_examples([base, secret_in_subject, secret_in_target], withheld)
        self.assertEqual(json.loads(example["row"]["input"])["incoming"], "Can we meet at noon?\n\n[link]\n\n[link]")
        self.assertEqual(example["row"]["output"], base["output"])
        self.assertEqual(withheld["unusable_or_credentialed_target"], 2)


if __name__ == "__main__":
    unittest.main()
