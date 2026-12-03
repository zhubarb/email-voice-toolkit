"""Group near-identical sent messages, such as one outreach template sent to many people.

Bodies are normalised (standalone greeting dropped, digits and case folded).
Long bodies use MinHash candidates confirmed by exact Jaccard similarity.
Short substantive bodies use a stricter exact match after normalisation.
"""
from __future__ import annotations

import hashlib
import random
import re

GREETING = re.compile(r"^(hi|hello|hey|dear|good (morning|afternoon|evening))\b.*$", re.IGNORECASE)
PRIME = (1 << 61) - 1
PERMUTATIONS = 64
BANDS, ROWS = 16, 4
MIN_WORDS = 25
THRESHOLD = 0.6


def _template_words(body: str) -> list[str]:
    lines = [l for l in body.splitlines() if l.strip()]
    if len(lines) > 1 and len(lines[0].split()) <= 5 and GREETING.match(lines[0].strip()):
        lines = lines[1:]
    return re.findall(r"\w+", re.sub(r"\d+", "0", " ".join(lines).casefold()))


def _shingles(words: list[str]) -> set[int]:
    return {
        int.from_bytes(hashlib.blake2b(" ".join(words[i:i + 5]).encode(), digest_size=8).digest(), "big")
        for i in range(max(1, len(words) - 4))
    }


def group_templates(items: list[tuple[str, str]]) -> dict[str, tuple[str, int]]:
    """Map message id -> (group id, group size) for groups of two or more messages."""
    rng = random.Random(20261126)
    perms = [(rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(PERMUTATIONS)]
    shingles: dict[str, set[int]] = {}
    buckets: dict[tuple, list[str]] = {}
    short: dict[tuple[str, ...], list[str]] = {}
    for msg_id, body in items:
        words = _template_words(body)
        if len(words) < MIN_WORDS:
            if len(words) >= 5:
                short.setdefault(tuple(words), []).append(msg_id)
            continue
        sh = _shingles(words)
        shingles[msg_id] = sh
        signature = [min((a * x + b) % PRIME for x in sh) for a, b in perms]
        for band in range(BANDS):
            key = (band, *signature[band * ROWS:(band + 1) * ROWS])
            buckets.setdefault(key, []).append(msg_id)

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    checked: set[tuple[str, str]] = set()
    for members in buckets.values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                pair = (a, b) if a < b else (b, a)
                if pair in checked:
                    continue
                checked.add(pair)
                sa, sb = shingles[a], shingles[b]
                if len(sa & sb) / len(sa | sb) >= THRESHOLD:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)

    groups: dict[str, list[str]] = {}
    for msg_id in shingles:
        groups.setdefault(find(msg_id), []).append(msg_id)
    result: dict[str, tuple[str, int]] = {}
    for members in [*groups.values(), *short.values()]:
        if len(members) > 1:
            group_id = "tpl-" + hashlib.sha1(min(members).encode()).hexdigest()[:10]
            for msg_id in members:
                result[msg_id] = (group_id, len(members))
    return result
