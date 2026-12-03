"""Split annotated conversations and export prompt-masked Alpaca SFT data."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from .annotations import audit_annotations, latest_incoming
from .dedupe import group_templates
from .privacy import credentialed_target, redact_input
from .storage import digest, new_directory, write_private
from .threads import _UnionFind

SOURCE_FILES = {"train": "train.json", "validation": "validation.json", "test": "sealed-test.json"}
TEMPLATE = "qwen3"
ENABLE_THINKING = False
INSTRUCTION = (
    "Draft an email in the account owner's voice using the intent and context provided. "
    "Preserve the facts, ask and commitments. Return only the finished email. "
    "Include a Subject line for a new thread."
)


def normal(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def make_examples(source, withheld):
    examples = []
    for row in source:
        kind = row["message_type"]
        if kind not in {"reply", "opener", "chaser"} or not row["thread_key"]:
            raise ValueError(f"Invalid message type or missing thread: {row['id']}")
        incoming = latest_incoming(row["incoming"]) if kind == "reply" else None
        if kind == "reply" and not incoming:
            withheld["empty_incoming_after_quote_removal"] += 1
            continue
        body = row["output"]
        target = body
        if kind == "opener" and row["subject"]:
            header = "Subject: " + row["subject"]
            if body.partition("\n")[0] != header:
                target = header + "\n\n" + body
        if not body.strip() or credentialed_target(target):
            withheld["unusable_or_credentialed_target"] += 1
            continue
        normal_body = normal(body)
        if incoming and len(normal_body.split()) >= 12 and normal_body in normal(incoming):
            withheld["target_repeated_in_incoming"] += 1
            continue
        fields = {"message_type": kind, "subject": row["subject"],
                  "incoming": incoming, "intent": row["intent"]}
        if kind == "chaser":
            fields["previous_sent"] = row["previous_sent_context"]
        safe_fields = {k: redact_input(v) for k, v in fields.items()}
        examples.append({
            "id": row["id"], "thread_key": row["thread_key"], "message_id": row["message_id"],
            "parent_id": row["parent_message_id"], "body": body,
            "row": {"instruction": INSTRUCTION, "input": json.dumps(safe_fields, ensure_ascii=False),
                    "output": target},
        })
    return examples


def grouped(examples):
    union = _UnionFind()
    templates = group_templates([(row["id"], row["body"]) for row in examples])
    for row in examples:
        identifier = row["id"]
        union.union(identifier, "thread:" + row["thread_key"])
        for key in ("message_id", "parent_id"):
            if row[key]:
                union.union(identifier, "message:" + row[key])
        if identifier in templates:
            union.union(identifier, "template:" + templates[identifier][0])
        fingerprint = sha256(normal(row["body"]).encode()).hexdigest()
        union.union(identifier, "exact:" + fingerprint)
    groups = defaultdict(list)
    for row in examples:
        groups[union.find(row["id"])].append(row)
    return [groups[key] for key in sorted(groups)]


def allocate(examples, validation_fraction, test_fraction, seed):
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than one")
    groups = grouped(examples)
    if len(groups) < 3:
        raise ValueError("Need at least three independent thread or template groups")
    random.Random(seed).shuffle(groups)
    splits = {name: [] for name in SOURCE_FILES}
    for split, fraction, reserve in (("test", test_fraction, 2), ("validation", validation_fraction, 1)):
        target = max(1, round(len(examples) * fraction))
        kept, taken = [], 0
        for group in groups:
            remaining = target - len(splits[split])
            if len(groups) - taken > reserve and remaining > 0 and len(group) <= 2 * remaining:
                splits[split].extend(group)
                taken += 1
            else:
                kept.append(group)
        if not taken:
            # Every group was too large for the target. Keep the split nonempty.
            smallest = min(range(len(kept)), key=lambda i: len(kept[i]))
            splits[split].extend(kept.pop(smallest))
        groups = kept
    splits["train"] = [row for group in groups for row in group]
    if any(not values for values in splits.values()) or sum(map(len, splits.values())) != len(examples):
        raise ValueError("Could not build three disjoint group splits")
    return splits


def reuse_splits(examples, manifest, withheld):
    report = json.loads(manifest.read_text())
    ids = report["ids"]
    previous = {}
    for split in SOURCE_FILES:
        for identifier in ids[split]:
            if identifier in previous:
                raise ValueError("The pinned report has duplicate case IDs")
            previous[identifier] = split
    by_id = {row["id"]: row for row in examples}
    splits = {name: [] for name in SOURCE_FILES}
    for split in ("validation", "test"):
        filename = SOURCE_FILES[split]
        path = manifest.parent / filename
        if digest(path) != report["files_sha256"][filename]:
            raise ValueError(f"The pinned {split} file changed")
        if any(identifier not in by_id for identifier in ids[split]):
            raise ValueError(f"An existing {split} case is missing or no longer eligible")
        splits[split] = [by_id[identifier] for identifier in ids[split]]
        if [row["row"] for row in splits[split]] != json.loads(path.read_text()):
            raise ValueError(f"A pinned {split} row changed. Preserve the original evaluation bundle.")
    for group in grouped(examples):
        labels = {previous[row["id"]] for row in group if row["id"] in previous}
        if len(labels) > 1:
            raise ValueError("A thread, parent message, or template joins two pinned splits")
        if labels & {"validation", "test"}:
            withheld["new_case_related_to_pinned_evaluation"] += sum(
                row["id"] not in previous for row in group
            )
        else:
            splits["train"].extend(group)
    if any(not records for records in splits.values()):
        raise ValueError("The pinned export needs nonempty training, validation, and test splits")
    return splits


def export_sft(candidates, packets, annotations, output, model, validation_fraction, test_fraction,
               seed, pin_splits=None):
    source, withheld = audit_annotations(candidates, packets, annotations)
    examples = make_examples(source, withheld)
    if pin_splits is None:
        splits = allocate(examples, validation_fraction, test_fraction, seed)
    else:
        splits = reuse_splits(examples, pin_splits, withheld)
    with new_directory(output) as bundle:
        for name, filename in SOURCE_FILES.items():
            write_private(bundle / filename, [row["row"] for row in splits[name]])
        # The test split is absent from the trainer registry.
        write_private(bundle / "dataset_info.json", {
            "email_train": {"file_name": SOURCE_FILES["train"], "formatting": "alpaca",
                            "columns": {"prompt": "instruction", "query": "input", "response": "output"}},
            "email_validation": {"file_name": SOURCE_FILES["validation"], "formatting": "alpaca",
                                 "columns": {"prompt": "instruction", "query": "input", "response": "output"}},
        })
        write_private(bundle / "qwen3-lora.json", {
            "model_name_or_path": model, "stage": "sft", "do_train": True,
            "finetuning_type": "lora", "lora_rank": 8, "lora_target": "all",
            "template": TEMPLATE, "enable_thinking": ENABLE_THINKING,
            "train_on_prompt": False, "cutoff_len": 4096,
            "dataset_dir": str(output.resolve()), "dataset": "email_train", "eval_dataset": "email_validation",
            "output_dir": str((output / "checkpoints").resolve()), "logging_strategy": "epoch",
            "save_strategy": "epoch", "eval_strategy": "epoch", "eval_on_start": True,
            "report_to": "none", "bf16": True, "learning_rate": 1e-4, "warmup_steps": 7,
            "lr_scheduler_type": "cosine", "num_train_epochs": 3,
            "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 8, "seed": seed, "prediction_loss_only": True,
        })
        report = {
            "seed": seed, "counts": {name: len(records) for name, records in splits.items()},
            "withheld": dict(withheld),
            "ids": {name: [row["id"] for row in records] for name, records in splits.items()},
            "files_sha256": {f.name: digest(f) for f in bundle.iterdir()},
        }
        if pin_splits is not None:
            report["pinned_report_sha256"] = digest(pin_splits)
        write_private(bundle / "export-report.json", report)
    return report
