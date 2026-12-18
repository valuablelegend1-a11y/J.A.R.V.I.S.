from __future__ import annotations

import re
from collections import Counter

from common import (
    count_tokens,
    normalize_text,
    simhash64,
    simhash_to_hex,
    stable_hash,
    turns_normalized_key,
    turns_to_block,
    word_tokens,
)

_TURN_RE = re.compile(
    r"(<\|user\|>|<\|jarvis\|>)\s*(.*?)(?=<\|user\|>|<\|jarvis\|>|<\|end\|>|\Z)",
    re.DOTALL,
)

_GENERIC_LEAK_PATTERNS = [
    r"<\|system\|>",
    r"\bI should\b",
    r"\bThen I should\b",
    r"\btool_executed\b",
    r"\breply warmly\b",
    r"\bclaim any tool\b",
]

_REASONING_PATTERNS = [
    r"<\s*(think|reasoning|analysis|thought)\s*>",
    r"\b(reasoning|analysis|thought process|chain of thought)\s*:",
    r"\b(let me think|step[- ]by[- ]step|I will reason|my reasoning|my analysis)\b",
]

_AI_IDENTITY_PATTERNS = [
    r"\bchatgpt\b",
    r"\bclaude\b",
    r"\bgemini\b",
    r"\bopenai\b",
    r"\banthropic\b",
    r"\bcopilot\b",
    r"\bsiri\b",
    r"\balexa\b",
    r"\bgoogle assistant\b",
    r"\bas an ai\b",
    r"\bas a language model\b",
    r"\blanguage model\b",
]

_TOOL_CLAIM_PATTERNS = [
    r"\bI (checked|looked up|opened|ran|executed|searched|read|verified)\b",
    r"\bI'?ve (already )?(checked|looked up|opened|ran|executed|searched|read|verified|programmed|reserved|adjusted|set|calculated|scheduled|updated|saved|found|created|sent|started|listed|summarized|filed|preheated|brewed|prepared|warmed|heated|ground|poured)\b",
    r"\bI (have|had) (already )?(programmed|reserved|adjusted|set|calculated|scheduled|updated|saved|found|created|sent|started|listed|summarized|filed|preheated|brewed|prepared|warmed|heated|ground|poured)\b",
    r"\bI'?m (programming|adjusting|reserving|calculating|scheduling|updating|saving|filing)\b",
    r"\bI (am|will be) (programming|adjusting|reserving|calculating|scheduling|updating|saving|filing)\b",
    r"\bI will (adjust|check|open|set|reserve|program|schedule|update|save|find|create|list|summarize|file)\b",
    r"\bLet me (adjust|check|open|set|reserve|program|schedule|update|save|find|create|list|summarize|file)\b",
    r"\baccording to (my |the )?tools?\b",
    r"\btool[_ -]?executed\b",
    r"\bI can see your screen\b",
    r"\bcurrent time is \d",
    r"\b\d{1,2}[:-]\d{2}\b",
    r"\bbattery: ?\d{1,3}%",
    r"\bCPU \d{1,3}%",
    r"\b\d{1,3}% chance of (rain|snow)\b",
    r"\b(current|today'?s) (weather|forecast)\b",
]

_COPYRIGHT_PATTERNS = [
    r"\b(movie quote|film quote|script excerpt|copyrighted dialogue)\b",
]

_COMMENTARY_PREFIX_RE = re.compile(
    r"^(conversation|example|block|sample)\s*\d*\s*:?"
    r"|^original\s*:?|^new\s*:?|^-\s*$"
    r"|^(sure|certainly|of course)[,!.]?\s*$"
    r"|^(here are|here is|below are|below is)\b.*$",
    re.IGNORECASE,
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "so", "that",
    "the", "then", "there", "this", "to", "was", "we", "what", "when", "with",
    "you", "your", "sir", "yes", "no", "do", "does", "did", "have", "has",
}

_COHERENCE_CUES = {
    "you", "your", "we", "us", "take", "start", "need", "should", "can",
    "will", "next", "first", "stop", "continue", "right", "good", "fair",
    "sorry", "excellent", "brave", "classic", "unfortunate", "reasonable",
    "worth", "help", "sort", "plan", "break", "minute", "reset", "moment",
    "step", "task", "work", "today", "schedule", "momentum", "recover",
}


def _compiled(patterns):
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def _normalize_apostrophes(text):
    return str(text).replace("\u2018", "'").replace("\u2019", "'").replace("\u02bc", "'")


_LEAK_RE = _compiled(_GENERIC_LEAK_PATTERNS)
_REASON_RE = _compiled(_REASONING_PATTERNS)
_AI_RE = _compiled(_AI_IDENTITY_PATTERNS)
_TOOL_RE = _compiled(_TOOL_CLAIM_PATTERNS)
_COPY_RE = _compiled(_COPYRIGHT_PATTERNS)


def has_forbidden(text, cfg):
    if not text:
        return None
    text = _normalize_apostrophes(text)
    for regex in _LEAK_RE:
        if regex.search(text):
            return "leak_pattern"
    filt = cfg.get("filtering", {})
    if filt.get("reject_reasoning_tags", True):
        for regex in _REASON_RE:
            if regex.search(text):
                return "reasoning_or_commentary"
    if filt.get("reject_other_ai_identities", True):
        for regex in _AI_RE:
            if regex.search(text):
                return "other_ai_identity"
    if filt.get("reject_tool_claims", True):
        for regex in _TOOL_RE:
            if regex.search(text):
                return "unverified_tool_claim"
    if filt.get("reject_copyright_quotes", True):
        for regex in _COPY_RE:
            if regex.search(text):
                return "copyright_marker"
    return None


def parse_turns(chunk):
    turns = []
    for marker, raw in _TURN_RE.findall(chunk):
        text = normalize_text(raw)
        if not text:
            continue
        role = "user" if marker == "<|user|>" else "jarvis"
        turns.append({"role": role, "text": text})
    return turns


def _strip_code_fence(raw):
    raw = raw.strip()
    if not raw.startswith("```"):
        return raw
    lines = raw.splitlines()
    lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _strip_chunk_leading_noise(chunk, cfg):
    lines = chunk.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[0].lstrip().startswith("<|"):
        line = lines[0].strip()
        bad = has_forbidden(line, cfg)
        if bad:
            raise ValueError(bad)
        if _COMMENTARY_PREFIX_RE.match(line):
            lines.pop(0)
            while lines and not lines[0].strip():
                lines.pop(0)
            continue
        raise ValueError("text_outside_markers")
    return "\n".join(lines)


def _coherence_score(turns, cfg):
    openers = [o.lower() for o in cfg.get("filtering", {}).get("generic_openers", [])]
    scores = []
    for i in range(0, len(turns) - 1, 2):
        user, jarvis = turns[i], turns[i + 1]
        if user["role"] != "user" or jarvis["role"] != "jarvis":
            return 0.0
        overlap = (set(word_tokens(user["text"])) & set(word_tokens(jarvis["text"]))) - _STOPWORDS
        reply = jarvis["text"].lower()
        reply_words = set(word_tokens(reply))
        cue_hit = bool(reply_words & _COHERENCE_CUES)
        opener_hit = any(reply.startswith(opener) for opener in openers) or reply.startswith(
            ("right", "good", "fair", "understood", "of course", "certainly", "i see")
        )
        scores.append(1.0 if (overlap or cue_hit or opener_hit) else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def _repetition_check(turns, cfg):
    filt = cfg.get("filtering", {})
    jarvis = [t["text"].strip().lower() for t in turns if t["role"] == "jarvis"]
    if not jarvis:
        return "no_jarvis_turns"

    distinct_ratio = len(set(jarvis)) / len(jarvis)
    if distinct_ratio < float(filt.get("min_distinct_jarvis_replies", 0.6)):
        return "repeated_jarvis_replies"

    tokens = []
    for text in jarvis:
        tokens.extend(word_tokens(text))
    if len(tokens) >= 3:
        trigrams = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
        counts = Counter(trigrams)
        max_ratio = max(counts.values()) / len(trigrams)
        if max_ratio > float(filt.get("max_repeated_3gram_ratio", 0.12)):
            return "repeated_phrasing"

    openers = [o.lower() for o in filt.get("generic_openers", [])]
    generic = sum(1 for text in jarvis if any(text.startswith(o) for o in openers))
    if openers and generic / len(jarvis) > float(filt.get("max_generic_opener_ratio", 0.6)):
        return "generic_openers"

    return None


def validate_turns(turns, cfg):
    filt = cfg.get("filtering", {})
    gen = cfg.get("generation", {})

    min_turns, max_turns = gen.get("turns_per_conversation", [4, 6])
    if not (int(min_turns) <= len(turns) <= int(max_turns)):
        return False, "turn_count"

    if turns[0]["role"] != "user" or turns[-1]["role"] != "jarvis":
        return False, "role_order"

    min_chars = int(filt.get("min_chars_per_turn", 8))
    max_chars = int(filt.get("max_chars_per_turn", 500))
    for i, turn in enumerate(turns):
        expected = "user" if i % 2 == 0 else "jarvis"
        if turn["role"] != expected:
            return False, "alternation"
        if not (min_chars <= len(turn["text"]) <= max_chars):
            return False, "turn_length"
        bad = has_forbidden(turn["text"], cfg)
        if bad:
            return False, bad

    text = turns_to_block(turns)
    tokens = count_tokens(text, cfg["tokenizer"]["encoding"])
    if not (int(filt.get("min_conversation_tokens", 60)) <= tokens <= int(filt.get("max_conversation_tokens", 1000))):
        return False, "conversation_tokens"

    repetition = _repetition_check(turns, cfg)
    if repetition:
        return False, repetition

    score = _coherence_score(turns, cfg)
    if score < float(filt.get("min_coherence_score", 0.5)):
        return False, "coherence"

    return True, ""


def make_record(turns, cfg, category, request_id, model):
    text = turns_to_block(turns)
    norm = turns_normalized_key(turns)
    bits = simhash64(text, cfg["tokenizer"]["encoding"])
    return {
        "id": stable_hash(norm),
        "category": category,
        "request_id": request_id,
        "model": model,
        "turns": turns,
        "text": text,
        "tokens": count_tokens(text, cfg["tokenizer"]["encoding"]),
        "norm": norm,
        "simhash": bits,
        "simhash_hex": simhash_to_hex(bits),
        "tags": ["synthetic", category, "jarvis_style"],
    }


def parse_and_filter(raw_output, cfg, category, request_id, model):
    raw = _strip_code_fence(raw_output).replace("\r\n", "\n").replace("\r", "\n")

    first = raw.find("<|user|>")
    last = raw.rfind("<|end|>")
    if first < 0 or last < 0 or last < first:
        return [], [{"reason": "no_conversation_blocks", "preview": raw[:200]}]

    prefix_bad = has_forbidden(raw[:first], cfg)
    if prefix_bad:
        return [], [{"reason": prefix_bad, "preview": raw[:200]}]
    suffix_bad = has_forbidden(raw[last + len("<|end|>"):], cfg)
    if suffix_bad:
        return [], [{"reason": suffix_bad, "preview": raw[-200:]}]

    body = raw[first:last + len("<|end|>")]
    accepted = []
    rejections = []

    for chunk in body.split("<|end|>"):
        if not chunk.strip():
            continue
        try:
            chunk = _strip_chunk_leading_noise(chunk, cfg)
        except ValueError as exc:
            rejections.append({"reason": str(exc), "preview": chunk.strip()[:200]})
            continue

        for line in chunk.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if not (stripped.startswith("<|user|>") or stripped.startswith("<|jarvis|>")):
                rejections.append({"reason": "text_outside_markers", "preview": stripped[:200]})
                break
        else:
            turns = parse_turns(chunk)
            ok, reason = validate_turns(turns, cfg)
            if not ok:
                rejections.append({"reason": reason, "preview": chunk.strip()[:200]})
                continue
            accepted.append(make_record(turns, cfg, category, request_id, model))

    return accepted, rejections
