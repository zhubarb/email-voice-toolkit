"""Freeze development prompts, generate drafts, and make an offline blind ballot."""

from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import random
from random import SystemRandom

from .export import ENABLE_THINKING, SOURCE_FILES, TEMPLATE
from .storage import digest, new_directory, write_private, write_text

GENERATION = {
    "do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
    "min_p": 0.0, "max_new_tokens": 512, "enable_thinking": ENABLE_THINKING,
}
PROMPT_FORMAT = "qwen3-no-thinking-v1"
RATINGS = ("Send unchanged", "Minor edits", "Rewrite")
VOICE = ("Sounds like me", "Close but not quite", "Does not sound like me")


def read(path):
    return json.loads(path.read_text())


def alpaca_prompt(row):
    return "\n".join(part for part in (row["instruction"], row["input"]) if part)


def dataset(bundle, split):
    if split not in {"validation", "test"}:
        raise ValueError("Draft review uses the validation or final test split")
    path = bundle / SOURCE_FILES[split]
    if digest(path) != read(bundle / "export-report.json")["files_sha256"][path.name]:
        raise ValueError("The frozen dataset changed")
    return path, read(path)


def freeze(bundle, output, split, count, seed, confirm_final_test=False):
    if split == "test" and not confirm_final_test:
        raise ValueError("Final test prompts require --confirm-final-test")
    config = read(bundle / "qwen3-lora.json")
    if config.get("template") != TEMPLATE or config.get("enable_thinking") is not ENABLE_THINKING:
        raise ValueError("The exported training template differs from the draft template")
    path, rows = dataset(bundle, split)
    if count < 1 or count > len(rows):
        raise ValueError(f"Sample size must be between 1 and {len(rows)}")
    rng = random.Random(seed)
    checksum = digest(path)
    cases = []
    for index in rng.sample(range(len(rows)), count):
        row = rows[index]
        identifier = sha256(f"{checksum}:{index}".encode()).hexdigest()[:16]
        cases.append({"id": identifier, "index": index,
                      "prompt": alpaca_prompt(row), "seed": rng.randrange(2**31)})
    with new_directory(output) as folder:
        write_private(folder / "samples.json", {
            "split": split, "dataset_sha256": checksum, "generation": GENERATION,
            "prompt_format": PROMPT_FORMAT, "final_test_confirmed": split == "test",
            "selection_seed": seed, "cases": cases,
        })
    return len(cases)


def review_samples(path):
    packet = read(path)
    if packet.get("prompt_format") != PROMPT_FORMAT:
        raise ValueError("Freeze new review prompts for the current training template")
    if packet["split"] == "test" and not packet.get("final_test_confirmed"):
        raise ValueError("The final test prompts have not been confirmed")
    return packet


def generate(samples, model_path, output, adapter):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    model_path = model_path.resolve(strict=True)
    if not model_path.is_dir() or not torch.cuda.is_available():
        raise RuntimeError("A local snapshot directory and a PyTorch GPU device are required")
    if adapter is not None:
        adapter = adapter.resolve(strict=True)
    packet = review_samples(samples)
    run = {"snapshot": str(model_path), "adapter": str(adapter) if adapter else None,
           "samples_sha256": digest(samples), "generation": packet["generation"]}
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    meta = output / "run.json"
    if meta.exists() and read(meta) != run:
        raise ValueError("The draft folder belongs to a different run")
    if not meta.exists():
        if any(output.iterdir()):
            raise ValueError("The draft folder contains an unrelated run")
        write_private(meta, run)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True,
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    options = packet["generation"].copy()
    thinking = options.pop("enable_thinking")
    for n, case in enumerate(packet["cases"], 1):
        if not re_id(case["id"]):
            raise ValueError("Invalid case ID")
        result = output / (case["id"] + ".json")
        if result.exists():
            continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": case["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
        )
        encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        set_seed(case["seed"])
        with torch.inference_mode():
            generated = model.generate(**encoded, **options)[0, encoded["input_ids"].shape[-1]:]
        draft = tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not draft:
            raise RuntimeError(f"No draft text for case {case['id']}")
        write_private(result, {"case": case["id"], "draft": draft, "generated_tokens": len(generated)})
        print(f"{n}/{len(packet['cases'])} drafts complete", flush=True)


def re_id(identifier):
    return isinstance(identifier, str) and len(identifier) == 16 and all(
        mark in "0123456789abcdef" for mark in identifier
    )


def ballot(bundle, samples, runs, output):
    if not 1 <= len(runs) <= 4:
        raise ValueError("Supply one to four runs")
    packet = review_samples(samples)
    path, rows = dataset(bundle, packet["split"])
    if digest(path) != packet["dataset_sha256"]:
        raise ValueError("Sample and split do not match")
    sample_hash = digest(samples)
    metadata = [read(run / "run.json") for run in runs]
    for meta in metadata:
        if meta["samples_sha256"] != sample_hash or meta["generation"] != packet["generation"]:
            raise ValueError("Drafts used a different frozen sample or decoding settings")
    arms = list(range(len(runs)))
    ids = [case["id"] for case in packet["cases"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case ID")
    shuffled = {identifier: SystemRandom().sample(arms, len(arms)) for identifier in ids}
    cards = []
    for index, case in enumerate(packet["cases"], 1):
        identifier = case["id"]
        if not re_id(identifier):
            raise ValueError("Invalid case ID")
        row = rows[case["index"]]
        if case["prompt"] != alpaca_prompt(row):
            raise ValueError("Prompt differs from the frozen validation row")
        context = json.loads(row["input"])
        texts = []
        for arm in shuffled[identifier]:
            result = read(runs[arm] / (identifier + ".json"))
            if result["case"] != identifier or not result["draft"].strip():
                raise ValueError("Missing or invalid draft")
            texts.append(f'<template><div class="mail">{escape(result["draft"])}</div></template>')
        details = []
        for field, label in (("subject", "Subject"), ("incoming", "Incoming"),
                             ("previous_sent", "Previous sent context")):
            if context.get(field):
                details.append(f'<h4>{label}</h4><div class="mail">{escape(context[field])}</div>')
        kind = {"reply": "Reply", "opener": "New thread", "chaser": "Unanswered follow-up"}[
            context["message_type"]
        ]
        cards.append(
            f'<section class="case" data-case="{identifier}" hidden>'
            f'<p class="case-label">Case {index} of {len(ids)}</p>'
            f'<h2 tabindex="-1">{kind}</h2><aside><h3>Intent</h3><p>{escape(context["intent"])}</p>'
            f'<details><summary>Email context</summary>{"".join(details)}</details></aside>'
            f'{"".join(texts)}<template><article class="sent"><h3 tabindex="-1">Sent email</h3>'
            f'<div class="mail">{escape(row["output"])}</div></article></template></section>'
        )
    content = "\n".join(cards)
    identity = sha256((sample_hash + content).encode()).hexdigest()
    template = Path(__file__).with_name("review.html").read_text()
    letters = list("ABCD"[:len(arms)])
    page = template.replace("REVIEW_ID", identity).replace("LETTERS_JSON", json.dumps(letters))
    page = page.replace("<!-- CASES -->", content)
    with new_directory(output) as folder:
        write_text(folder / "review.html", page)
        write_private(folder / "review-key.json", {"review_id": identity,
                    "positions": shuffled, "runs": metadata})
    return len(cards)


def score(review_key, ratings_path, allow_partial=False):
    key, ballot = read(review_key), read(ratings_path)
    if ballot.get("review_id") != key["review_id"]:
        raise ValueError("The exported ratings belong to a different review")
    total_cases = len(key["positions"])
    result = [{"run": run, "ratings": Counter(), "voice": Counter(),
               "rated": 0, "expected": total_cases, "factual_or_intent_errors": 0}
              for run in key["runs"]]
    seen = set()
    for row in ballot["ratings"]:
        identifier = row["case"]
        if identifier in seen or identifier not in key["positions"]:
            raise ValueError("Unexpected or duplicate case in ratings")
        seen.add(identifier)
        for letter, arm in zip("ABCD", key["positions"][identifier]):
            item = row.get(letter)
            if item is None:
                continue
            if (item.get("rating") not in RATINGS or item.get("voice") not in VOICE
                    or not isinstance(item.get("factual_or_intent_error"), bool)):
                raise ValueError("A rating contains unexpected values")
            result[arm]["ratings"][item["rating"]] += 1
            result[arm]["voice"][item["voice"]] += 1
            result[arm]["rated"] += 1
            result[arm]["factual_or_intent_errors"] += item["factual_or_intent_error"]
    if not allow_partial and any(arm["rated"] != total_cases for arm in result):
        raise ValueError("The ballot is incomplete. Use --allow-partial to inspect progress.")
    return result
