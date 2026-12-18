from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parent

_ENCODERS = {}


def resolve_path(value, base=None):
    p = Path(value)
    if p.is_absolute():
        return p
    return ((base or PIPELINE_ROOT) / p).resolve()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            yield json.loads(line)


def write_jsonl(path, objects):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for obj in objects:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def normalize_text(text):
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split()).strip()


def stable_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:20]


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def get_encoder(encoding="gpt2"):
    if encoding not in _ENCODERS:
        import tiktoken

        _ENCODERS[encoding] = tiktoken.get_encoding(encoding)
    return _ENCODERS[encoding]


def count_tokens(text, encoding="gpt2"):
    return len(get_encoder(encoding).encode(text))


def simhash64(text, encoding="gpt2"):
    tokens = get_encoder(encoding).encode(normalize_text(text))
    if not tokens:
        return 0
    counts = Counter(tokens)
    vector = [0] * 64
    for token, weight in counts.items():
        digest = hashlib.blake2b(str(token).encode("ascii"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        for i in range(64):
            vector[i] += weight if (value >> i) & 1 else -weight
    bits = 0
    for i, value in enumerate(vector):
        if value > 0:
            bits |= 1 << i
    return bits


def hamming64(a, b):
    return (a ^ b).bit_count()


def simhash_to_hex(bits):
    return f"{bits & ((1 << 64) - 1):016x}"


def simhash_from_hex(value):
    return int(value, 16)


_WORD_RE = re.compile(r"[a-z0-9']+")


def word_tokens(text):
    return _WORD_RE.findall(normalize_text(text).lower())


def jaccard_tokens(a, b):
    ta, tb = set(word_tokens(a)), set(word_tokens(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def turns_to_block(turns):
    lines = []
    for turn in turns:
        role = turn.get("role", "").strip().lower()
        text = normalize_text(turn.get("text", ""))
        if role not in {"user", "jarvis"} or not text:
            raise ValueError(f"Invalid turn: {turn!r}")
        lines.append(f"<|{role}|> {text}")
    lines.append("<|end|>")
    return "\n".join(lines)


def turns_normalized_key(turns):
    return "\n".join(f"{t['role']}:{normalize_text(t['text']).lower()}" for t in turns)
