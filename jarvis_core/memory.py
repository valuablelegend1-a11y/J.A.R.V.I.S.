from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
import json
from pathlib import Path
import re
import uuid


@dataclass
class MemoryItem:
    id: str
    text: str
    created_at: str
    tags: list[str]
    source: str = "user"


class MemoryStore:
    def __init__(self, path="data/memory/memories.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write([])

    def remember(self, text, tags=None, source="user"):
        text = clean_text(text)
        if not text:
            return None
        memories = self._read()
        item = MemoryItem(
            id=str(uuid.uuid4())[:8],
            text=text,
            created_at=datetime.now().isoformat(timespec="seconds"),
            tags=tags or infer_tags(text),
            source=source,
        )
        memories.append(asdict(item))
        self._write(memories)
        return item

    def remember_profile(self, key, text, tags=None):
        text = clean_text(text)
        key_tag = profile_key_tag(key)
        memories = [
            item for item in self._read()
            if not (item.get("source") == "profile" and key_tag in item.get("tags", []))
        ]
        merged_tags = unique_tags(["profile", key_tag] + (tags or infer_tags(text)))
        item = MemoryItem(
            id=str(uuid.uuid4())[:8],
            text=text,
            created_at=datetime.now().isoformat(timespec="seconds"),
            tags=merged_tags,
            source="profile",
        )
        memories.append(asdict(item))
        self._write(memories)
        return item

    def search(self, query, limit=5):
        query_terms = set(tokenize(query))
        if not query_terms:
            return self.recent(limit=limit)

        scored = []
        for item in self._read():
            haystack = " ".join([item.get("text", ""), " ".join(item.get("tags", []))])
            terms = set(tokenize(haystack))
            score = len(query_terms & terms)
            if query.lower() in haystack.lower():
                score += 3
            if score:
                scored.append((score, item))
        scored.sort(key=lambda pair: (pair[0], pair[1].get("created_at", "")), reverse=True)
        return [item for _, item in scored[:limit]]

    def recent(self, limit=5):
        return list(reversed(self._read()))[:limit]

    def all(self):
        return self._read()

    def forget(self, query):
        matches = self.search(query, limit=50)
        match_ids = {item["id"] for item in matches}
        if not match_ids:
            return []
        memories = [item for item in self._read() if item.get("id") not in match_ids]
        self._write(memories)
        return matches

    def _read(self):
        try:
            with self.path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _write(self, memories):
        with self.path.open("w", encoding="utf-8") as file:
            json.dump(memories, file, indent=2)


def clean_text(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text.strip(" .")


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


def infer_tags(text):
    stop = {"that", "this", "with", "from", "about", "remember", "please", "jarvis", "the", "and", "for"}
    tags = []
    for token in tokenize(text):
        if token not in stop and len(token) > 2 and token not in tags:
            tags.append(token)
        if len(tags) >= 6:
            break
    return tags


def profile_key_tag(key):
    key = re.sub(r"[^a-zA-Z0-9]+", "_", (key or "").lower()).strip("_")
    return f"profile_key_{key}" if key else "profile_key_unknown"


def unique_tags(tags):
    unique = []
    for tag in tags:
        if tag and tag not in unique:
            unique.append(tag)
    return unique[:10]


def format_memories(memories):
    if not memories:
        return "I do not have a matching memory yet, Sir."
    if len(memories) == 1:
        return f"I remember: {memories[0]['text']}."
    lines = [f"{index + 1}. {item['text']}" for index, item in enumerate(memories)]
    return "I found these memories: " + " ".join(lines)
