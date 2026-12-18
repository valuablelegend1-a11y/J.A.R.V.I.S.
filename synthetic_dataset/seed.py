from __future__ import annotations

import re
from pathlib import Path

from common import (
    count_tokens,
    normalize_text,
    read_jsonl,
    stable_hash,
    turns_normalized_key,
    turns_to_block,
    write_json,
    write_jsonl,
)

_TURN_RE = re.compile(
    r"(<\|user\|>|<\|jarvis\|>)\s*(.*?)(?=<\|user\|>|<\|jarvis\|>|<\|end\|>|\Z)",
    re.DOTALL,
)


def split_seed_blocks(text):
    return [block for block in text.split("<|end|>") if block.strip()]


def parse_turns(block):
    turns = []
    for role_marker, raw in _TURN_RE.findall(block):
        text = normalize_text(raw)
        if not text:
            continue
        role = "user" if role_marker == "<|user|>" else "jarvis"
        turns.append({"role": role, "text": text})
    return turns


def valid_seed_turns(turns, cfg):
    filt = cfg.get("filtering", {})
    max_chars = int(filt.get("max_chars_per_turn", 500))
    if len(turns) < 2:
        return False
    if turns[0]["role"] != "user" or turns[-1]["role"] != "jarvis":
        return False
    for i, turn in enumerate(turns):
        expected = "user" if i % 2 == 0 else "jarvis"
        if turn["role"] != expected:
            return False
        if not (1 <= len(turn["text"]) <= max_chars):
            return False
    return True


def prepare_seed(cfg):
    seed_path = Path(cfg["paths"]["seed_dataset"])
    if not seed_path.exists():
        raise FileNotFoundError(f"Seed dataset not found: {seed_path}")

    records = []
    seen = set()
    for block in split_seed_blocks(seed_path.read_text(encoding="utf-8", errors="ignore")):
        turns = parse_turns(block)
        if not valid_seed_turns(turns, cfg):
            continue
        key = turns_normalized_key(turns)
        if key in seen:
            continue
        seen.add(key)
        text = turns_to_block(turns)
        records.append(
            {
                "id": stable_hash(key),
                "turns": turns,
                "text": text,
                "norm": key,
                "tokens": count_tokens(text, cfg["tokenizer"]["encoding"]),
            }
        )

    out_dir = Path(cfg["paths"]["seed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "seed_conversations.jsonl", records)
    stats = {
        "source": str(seed_path),
        "conversations": len(records),
        "turns": sum(len(r["turns"]) for r in records),
        "tokens": sum(r["tokens"] for r in records),
        "tokenizer": cfg["tokenizer"]["encoding"],
    }
    write_json(out_dir / "seed_stats.json", stats)
    return records, stats


def load_seed(cfg):
    path = Path(cfg["paths"]["seed_dir"]) / "seed_conversations.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared seed not found: {path}. Run: python prepare_seed.py"
        )
    return list(read_jsonl(path))


def select_examples(records, category_cfg, n, rng):
    if not records or n <= 0:
        return []
    keywords = [k.lower() for k in category_cfg.get("keywords", [])]
    scored = []
    for rec in records:
        text = rec["text"].lower()
        hits = sum(1 for kw in keywords if kw in text)
        score = hits + rng.random() * 0.75
        scored.append((score, rec))
    scored.sort(key=lambda item: -item[0])
    return [rec for _, rec in scored[: min(n, len(scored))]]
