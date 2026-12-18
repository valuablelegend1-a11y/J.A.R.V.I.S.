from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "knowledge" / "knowledge.db"

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "sir", "that", "the", "this", "to", "what",
    "when", "where", "which", "who", "why", "with", "you",
}

FACTUAL_STARTS = (
    "what is ",
    "what are ",
    "who is ",
    "who was ",
    "where is ",
    "where are ",
    "when did ",
    "when was ",
    "define ",
    "explain ",
    "tell me about ",
)

NON_FACTUAL_MARKERS = (
    "what should",
    "should i",
    "should we",
    "how should",
    "can you",
    "could you",
    "would you",
    "remember",
    "search",
    "look up",
    "open",
    "type",
    "click",
    "press",
    "goodnight",
    "good night",
    "night",
    "hello",
    "hi",
    "thanks",
)

SUBJECTIVE_MARKERS = (
    "best",
    "better",
    "favorite",
    "favourite",
    "worst",
    "coolest",
    "nicest",
    "prettiest",
    "most beautiful",
    "most fun",
    "tastiest",
    "recommend",
    "do you think",
    "your opinion",
    "opinion",
)

CURRENT_MARKERS = (
    "current",
    "latest",
    "today",
    "tonight",
    "tomorrow",
    "yesterday",
    "recent",
    "newest",
    "live",
    "right now",
    "this week",
    "this month",
    "this year",
    "2026",
)


@dataclass
class KnowledgeHit:
    title: str
    text: str
    source: str
    score: float


class KnowledgeBase:
    def __init__(self, path=DEFAULT_DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self):
        return sqlite3.connect(self.path)

    def _ensure_schema(self):
        with self._connect() as conn:
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS documents "
                "USING fts5(title, text, source, tokenize='porter unicode61')"
            )

    def add_document(self, title, text, source="local"):
        title = clean_whitespace(title)
        text = clean_whitespace(text)
        if not title or len(text) < 80:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents(title, text, source) VALUES (?, ?, ?)",
                (title, text, source),
            )

    def clear(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM documents")

    def count(self):
        with self._connect() as conn:
            row = conn.execute("SELECT count(*) FROM documents").fetchone()
        return int(row[0] or 0)

    def search(self, query, limit=3):
        terms = content_terms(query)
        if not terms:
            return []
        hits = []
        seen = set()
        subject = question_subject(query)
        if subject:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT rowid, title, text, source FROM documents WHERE lower(title) = ? LIMIT ?",
                    (subject.lower(), limit),
                ).fetchall()
            for rowid, title, text, source in rows:
                overlap = len(set(terms) & set(content_terms(f"{title} {text}")))
                hits.append(KnowledgeHit(title=title, text=text, source=source, score=100 + overlap))
                seen.add(rowid)

        fts_query = " OR ".join(escape_fts(term) for term in terms[:8])
        sql = (
            "SELECT rowid, title, text, source, bm25(documents) AS rank "
            "FROM documents WHERE documents MATCH ? ORDER BY rank LIMIT ?"
        )
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, (fts_query, limit * 5)).fetchall()
        except sqlite3.Error:
            rows = []
        query_set = set(terms)
        for rowid, title, text, source, rank in rows:
            if rowid in seen:
                continue
            overlap = len(query_set & set(content_terms(f"{title} {text}")))
            score = overlap + max(0.0, -float(rank))
            if subject and normalize_title(title) == subject.lower():
                score += 50
            if re.search(r"\[\d+\]$", title):
                score -= 10
            if text.lower().startswith(("external links", "references", "further reading")):
                score -= 20
            if overlap:
                hits.append(KnowledgeHit(title=title, text=text, source=source, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits

    def answer(self, prompt):
        hits = self.search(prompt, limit=2)
        if not hits or hits[0].score < 2:
            return ""
        subject = question_subject(prompt)
        if subject and normalize_title(hits[0].title) != subject and hits[0].score < 25:
            return ""
        sentence = best_sentence(prompt, hits[0].text)
        if not sentence:
            sentence = first_sentence(hits[0].text)
        if not sentence:
            return ""
        return f"{sentence}."


def clean_whitespace(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def content_terms(text):
    return [
        token for token in re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
        if len(token) > 2 and token not in STOP_WORDS
    ]


def escape_fts(term):
    return '"' + term.replace('"', '""') + '"'


def split_sentences(text):
    return [
        clean_whitespace(sentence).strip(" .")
        for sentence in re.split(r"(?<=[.!?])\s+", clean_whitespace(text))
        if len(sentence.strip()) > 20
    ]


def first_sentence(text):
    sentences = split_sentences(text)
    return sentences[0] if sentences else ""


def normalize_title(title):
    return re.sub(r"\s+\[\d+\]$", "", clean_whitespace(title).lower())


def question_subject(prompt):
    text = clean_whitespace(prompt).lower().strip(" ?.!").replace("what's", "what is")
    prefixes = [
        "what is ",
        "what are ",
        "who is ",
        "who was ",
        "where is ",
        "where are ",
        "define ",
        "explain ",
        "tell me about ",
    ]
    for prefix in prefixes:
        if text.startswith(prefix):
            subject = text[len(prefix):].strip(" ?.!:")
            return re.sub(r"^(the|a|an)\s+", "", subject)
    return ""


def best_sentence(prompt, text):
    terms = set(content_terms(prompt))
    if not terms:
        return first_sentence(text)
    scored = []
    for index, sentence in enumerate(split_sentences(text)[:12]):
        overlap = len(terms & set(content_terms(sentence)))
        if overlap:
            scored.append((overlap, -index, sentence))
    if not scored:
        return first_sentence(text)
    scored.sort(reverse=True)
    return scored[0][2]


def is_factual_question(prompt):
    text = clean_whitespace(prompt).lower().strip(" ?.!").replace("what's", "what is")
    if not text:
        return False
    if text in {"hello", "hi", "hey", "thanks", "thank you"}:
        return False
    if any(text.startswith(marker) for marker in NON_FACTUAL_MARKERS):
        return False
    if any(marker in text for marker in SUBJECTIVE_MARKERS):
        return False
    return text.startswith(FACTUAL_STARTS)


def should_web_fallback(prompt):
    text = clean_whitespace(prompt).lower()
    if not is_factual_question(text):
        return False
    if any(marker in text for marker in CURRENT_MARKERS):
        return True
    return False
