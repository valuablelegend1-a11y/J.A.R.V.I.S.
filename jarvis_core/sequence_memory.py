from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import uuid


@dataclass
class SequenceItem:
    id: str
    title: str
    steps: list[str]
    created_at: str
    tags: list[str]


class SequenceMemory:
    def __init__(self, path="data/memory/sequences.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write([])

    def remember(self, title, steps):
        title = clean_text(title)
        steps = [clean_text(step) for step in steps if clean_text(step)]
        if not title or not steps:
            return None
        items = [item for item in self._read() if item.get("title", "").lower() != title.lower()]
        item = SequenceItem(
            id=str(uuid.uuid4())[:8],
            title=title,
            steps=steps,
            created_at=datetime.now().isoformat(timespec="seconds"),
            tags=infer_tags(title + " " + " ".join(steps)),
        )
        items.append(asdict(item))
        self._write(items)
        return item

    def search(self, query, limit=5):
        query_terms = set(tokenize(query))
        if not query_terms:
            return self.recent(limit=limit)
        scored = []
        for item in self._read():
            haystack = " ".join([item.get("title", ""), " ".join(item.get("steps", [])), " ".join(item.get("tags", []))])
            terms = set(tokenize(haystack))
            score = len(query_terms & terms)
            if query.lower() in haystack.lower():
                score += 4
            if score:
                scored.append((score, item.get("created_at", ""), item))
        scored.sort(reverse=True)
        return [item for _, _, item in scored[:limit]]

    def recent(self, limit=5):
        return list(reversed(self._read()))[:limit]

    def all(self):
        return self._read()

    def forget(self, query):
        matches = self.search(query, limit=50)
        match_ids = {item.get("id") for item in matches}
        if not match_ids:
            return []
        items = [item for item in self._read() if item.get("id") not in match_ids]
        self._write(items)
        return matches

    def _read(self):
        try:
            with self.path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, list) else []
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _write(self, items):
        with self.path.open("w", encoding="utf-8") as file:
            json.dump(items, file, indent=2)


def clean_text(text):
    return re.sub(r"\s+", " ", (text or "")).strip(" .")


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


def infer_tags(text):
    stop = {"and", "for", "from", "how", "into", "make", "sequence", "step", "that", "the", "then", "with"}
    tags = []
    for token in tokenize(text):
        if len(token) > 2 and token not in stop and token not in tags:
            tags.append(token)
        if len(tags) >= 8:
            break
    return tags


def format_sequence(item):
    if not item:
        return "I do not have that sequence saved yet."
    steps = item.get("steps", [])
    if not steps:
        return f"{item.get('title', 'That sequence')} has no saved steps."
    formatted_steps = " ".join(f"{index + 1}. {step}" for index, step in enumerate(steps))
    return f"{item.get('title')}: {formatted_steps}"


def format_sequence_matches(items):
    if not items:
        return "I do not have a matching sequence saved yet."
    if len(items) == 1:
        return format_sequence(items[0])
    titles = "; ".join(item.get("title", "Untitled") for item in items)
    return f"I found these sequences: {titles}."