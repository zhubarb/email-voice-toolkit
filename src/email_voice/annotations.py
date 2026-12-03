"""Prepare local annotation packets and validate any provider's returned JSONL."""

from collections import Counter
import json
from pathlib import Path
import re

from .privacy import mask_packet
from .storage import digest, new_directory, rows, write_private, write_rows, write_text
from .text import clean_body

ATTACHMENT = re.compile(r"\[(?:image|attachment):[^\]]*\]", re.I)
QUOTE = re.compile(r"^\s*>")


def latest_incoming(text):
    body, flags = clean_body(text or "")
    if flags.get("text_in_quote"):
        return ""
    kept = "\n".join(line for line in body.splitlines() if not QUOTE.match(line)).strip()
    return kept if re.search(r"\w", ATTACHMENT.sub("", kept)) else ""


def by_id(records):
    index = {}
    for row in records:
        identifier = row.get("id")
        if not identifier or identifier in index:
            raise ValueError("Missing or duplicate case ID")
        index[identifier] = row
    return index


def make_packets(candidates, output, selection):
    source = by_id(rows(candidates))
    if selection is None:
        ids = list(source)
    else:
        ids = [line.strip() for line in selection.read_text().splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(source):
        raise ValueError("Supply unique candidate IDs from the staged archive")
    packets = []
    for identifier in ids:
        row = source[identifier]
        kind = row["message_type"]
        packet = {"id": identifier, "type": kind, "subject": mask_packet(row["subject"]),
                  "sent_note": mask_packet(row["output"])}
        if kind == "reply":
            packet["incoming"] = mask_packet(latest_incoming(row["incoming"]))[:1600]
        if kind == "follow_up":
            packet["previous_sent"] = mask_packet(row["previous_sent"])[:1600]
        packets.append(packet)
    with new_directory(output) as bundle:
        write_rows(bundle / "packets.jsonl", packets)
        prompt = Path(__file__).with_name("annotation-prompt.txt").read_text()
        write_text(bundle / "annotation-prompt.txt", prompt)
        write_private(bundle / "packet-report.json", {
            "candidates_sha256": digest(candidates),
            "packets_sha256": digest(bundle / "packets.jsonl"),
            "count": len(packets),
        })
    return len(packets)


def audit_annotations(candidates, packet_dir, annotations):
    source = by_id(rows(candidates))
    packet_path = packet_dir / "packets.jsonl"
    record = json.loads((packet_dir / "packet-report.json").read_text())
    if record["candidates_sha256"] != digest(candidates) or record["packets_sha256"] != digest(packet_path):
        raise ValueError("The candidates or packets changed after selection")
    packets = by_id(rows(packet_path))
    labels = by_id(rows(annotations))
    if (len(packets) != record["count"] or set(packets) != set(labels)
            or not set(packets) <= set(source)):
        raise ValueError("Each selected packet needs exactly one annotation")
    usable, withheld = [], Counter()
    for identifier, packet in packets.items():
        row = source[identifier]
        label = labels[identifier]
        if label.get("status") == "hold":
            if not isinstance(label.get("reason"), str) or not label["reason"].strip():
                raise ValueError(f"A held annotation needs a reason: {identifier}")
            withheld["curation_hold"] += 1
            continue
        intent = label.get("intent")
        if label.get("status") != "use" or not isinstance(intent, str) or not 0 < len(intent.split()) <= 65:
            raise ValueError(f"Invalid status or intent: {identifier}")
        evidence = label.get("evidence")
        if evidence is not None and (
            not isinstance(evidence, list) or not 1 <= len(evidence) <= 3
            or any(not isinstance(q, str) or not q or q not in packet["sent_note"] for q in evidence)
        ):
            raise ValueError(f"Evidence must match the masked sent note: {identifier}")
        row = {**row, "intent": intent.strip()}
        if row["message_type"] == "follow_up":
            context = label.get("previous_sent_context")
            if not isinstance(context, str) or not 0 < len(context.split()) <= 65:
                raise ValueError(f"A confirmed chaser needs a short previous-sent summary: {identifier}")
            row = {**row, "message_type": "chaser", "previous_sent_context": context.strip()}
        usable.append(row)
    return usable, withheld
