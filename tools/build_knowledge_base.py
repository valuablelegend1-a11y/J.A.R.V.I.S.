from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from jarvis_core.knowledge_base import KnowledgeBase, clean_whitespace


WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_REST_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"


def chunk_text(text, max_chars=1800):
    text = clean_whitespace(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current = []
    current_len = 0
    for sentence in sentences:
        sentence = clean_whitespace(sentence)
        if not sentence:
            continue
        if current and current_len + len(sentence) > max_chars:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def add_text_document(kb, title, text, source):
    for index, chunk in enumerate(chunk_text(text)):
        chunk_title = title if index == 0 else f"{title} [{index + 1}]"
        kb.add_document(chunk_title, chunk, source=source)


def load_text_files(kb, paths):
    allowed = {".txt", ".md", ".jsonl", ".json"}
    for raw_path in paths:
        path = Path(raw_path)
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        for file_path in files:
            if file_path.suffix.lower() not in allowed:
                continue
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if file_path.suffix.lower() == ".jsonl":
                for line_no, line in enumerate(text.splitlines(), start=1):
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    title = str(item.get("title") or item.get("id") or f"{file_path.name}:{line_no}")
                    body = str(item.get("text") or item.get("body") or item.get("content") or "")
                    add_text_document(kb, title, body, source=str(file_path))
            else:
                add_text_document(kb, file_path.stem, text, source=str(file_path))


def wikipedia_search(query, limit=5):
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": limit,
    }
    response = requests.get(
        WIKIPEDIA_SEARCH_URL,
        params=params,
        headers={"User-Agent": "JarvisKnowledgeBuilder/1.0"},
        timeout=20,
    )
    response.raise_for_status()
    data = response.json()
    return [item["title"] for item in data.get("query", {}).get("search", []) if item.get("title")]


def wikipedia_summary(title):
    response = requests.get(
        WIKIPEDIA_REST_URL.format(title=requests.utils.quote(title, safe="")),
        headers={"User-Agent": "JarvisKnowledgeBuilder/1.0"},
        timeout=20,
    )
    if response.status_code == 404:
        return "", ""
    if response.status_code == 429:
        return "", ""
    response.raise_for_status()
    data = response.json()
    page_title = data.get("title") or title
    text = data.get("extract") or ""
    return page_title, text


def load_wikipedia(kb, topics, per_topic):
    seen = set()
    for topic in topics:
        for title in wikipedia_search(topic, limit=per_topic):
            if title.lower() in seen:
                continue
            seen.add(title.lower())
            page_title, text = wikipedia_summary(title)
            if text:
                add_text_document(kb, page_title, text, source=f"wikipedia:{page_title}")
            time.sleep(0.35)


def load_wikipedia_pages(kb, titles):
    for title in titles:
        page_title, text = wikipedia_summary(title)
        if text:
            add_text_document(kb, page_title, text, source=f"wikipedia:{page_title}")
        time.sleep(0.35)


def load_hf_dataset(kb, dataset_name, config_name, split, text_field, title_field, limit, skip=0):
    from datasets import load_dataset

    if config_name:
        dataset = load_dataset(dataset_name, config_name, split=split, streaming=True)
    else:
        dataset = load_dataset(dataset_name, split=split, streaming=True)
    if skip:
        dataset = dataset.skip(skip)
    for index, item in enumerate(dataset):
        if index >= limit:
            break
        text = str(item.get(text_field) or "")
        title = str(item.get(title_field) or f"{dataset_name}:{index}")
        add_text_document(kb, title, text, source=f"hf:{dataset_name}:{split}")


def default_topics():
    return [
        "physics",
        "chemistry",
        "biology",
        "mathematics",
        "computer science",
        "programming language",
        "artificial intelligence",
        "robotics",
        "electronics",
        "engineering",
        "world history",
        "United States history",
        "geography",
        "astronomy",
        "economics",
        "philosophy",
        "ethics",
        "psychology",
        "literature",
        "government",
    ]


def core_pages():
    return [
        "Physics",
        "Chemistry",
        "Biology",
        "Mathematics",
        "Computer science",
        "Artificial intelligence",
        "Machine learning",
        "Robotics",
        "Electronics",
        "Engineering",
        "Algorithm",
        "Python (programming language)",
        "Internet",
        "World Wide Web",
        "World history",
        "History of the United States",
        "Geography",
        "Astronomy",
        "Economics",
        "Philosophy",
        "Ethics",
        "Psychology",
        "Literature",
        "Government",
        "Democracy",
        "Electricity",
        "Battery (electricity)",
        "Computer",
        "Operating system",
        "Database",
        "Neural network",
        "Transformer (deep learning architecture)",
    ]


def main():
    parser = argparse.ArgumentParser(description="Build Jarvis's local searchable knowledge database.")
    parser.add_argument("--db", default=str(PROJECT_ROOT / "data" / "knowledge" / "knowledge.db"))
    parser.add_argument("--clear", action="store_true", help="Erase existing documents before importing.")
    parser.add_argument("--wiki", action="store_true", help="Import Wikipedia summaries for broad default topics.")
    parser.add_argument("--wiki-core", action="store_true", help="Import a broad set of core Wikipedia pages by title.")
    parser.add_argument("--wiki-page", action="append", default=[], help="Specific Wikipedia page title to import.")
    parser.add_argument("--topic", action="append", default=[], help="Wikipedia topic to search and import.")
    parser.add_argument("--per-topic", type=int, default=8)
    parser.add_argument("--text", action="append", default=[], help="Text file or folder to import.")
    parser.add_argument("--hf-dataset", default="", help="Optional Hugging Face dataset name to stream.")
    parser.add_argument("--hf-config", default="", help="Optional Hugging Face dataset config name.")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-text-field", default="text")
    parser.add_argument("--hf-title-field", default="title")
    parser.add_argument("--hf-limit", type=int, default=5000)
    parser.add_argument("--hf-skip", type=int, default=0)
    args = parser.parse_args()

    kb = KnowledgeBase(args.db)
    if args.clear:
        kb.clear()

    if args.text:
        load_text_files(kb, args.text)

    topics = args.topic[:]
    if args.wiki and not topics:
        topics = default_topics()
    if topics:
        load_wikipedia(kb, topics, args.per_topic)

    pages = args.wiki_page[:]
    if args.wiki_core:
        pages.extend(core_pages())
    if pages:
        load_wikipedia_pages(kb, pages)

    if args.hf_dataset:
        load_hf_dataset(
            kb,
            args.hf_dataset,
            args.hf_config,
            args.hf_split,
            args.hf_text_field,
            args.hf_title_field,
            args.hf_limit,
            args.hf_skip,
        )

    print(f"Knowledge documents indexed: {kb.count():,}")


if __name__ == "__main__":
    main()
