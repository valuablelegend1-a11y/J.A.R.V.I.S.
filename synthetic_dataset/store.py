from __future__ import annotations

import sqlite3
from pathlib import Path

from common import (
    append_jsonl,
    hamming64,
    jaccard_tokens,
    now_iso,
    simhash64,
    simhash_from_hex,
    simhash_to_hex,
)


class Store:
    def __init__(self, cfg):
        self.cfg = cfg
        db_path = Path(cfg["paths"]["state_dir"]) / "pipeline.sqlite3"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.hamming_threshold = int(
            cfg.get("filtering", {}).get("simhash_hamming_distance", 3)
        )
        self.jaccard_threshold = float(
            cfg.get("filtering", {}).get("near_duplicate_jaccard_threshold", 0.86)
        )
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                norm TEXT NOT NULL,
                simhash_hex TEXT NOT NULL,
                tokens INTEGER NOT NULL,
                model TEXT,
                request_id TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS seed_conversations (
                id TEXT PRIMARY KEY,
                norm TEXT NOT NULL,
                simhash_hex TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS progress (
                category TEXT PRIMARY KEY,
                tokens INTEGER NOT NULL DEFAULT 0,
                accepted INTEGER NOT NULL DEFAULT 0,
                rejected INTEGER NOT NULL DEFAULT 0,
                requests INTEGER NOT NULL DEFAULT 0,
                request_cursor INTEGER NOT NULL DEFAULT 0,
                last_ts TEXT
            );

            CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                request_index INTEGER NOT NULL,
                status TEXT NOT NULL,
                accepted INTEGER NOT NULL DEFAULT 0,
                rejected INTEGER NOT NULL DEFAULT 0,
                generated_tokens INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                model TEXT,
                error TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def init_progress(self, categories):
        for category in categories:
            self.conn.execute(
                "INSERT OR IGNORE INTO progress(category) VALUES (?)", (category,)
            )
        self.conn.commit()

    def replace_seed(self, records):
        self.conn.execute("DELETE FROM seed_conversations")
        encoding = self.cfg["tokenizer"]["encoding"]
        for rec in records:
            bits = rec.get("simhash")
            if bits is None:
                bits = simhash64(rec["text"], encoding)
            self.conn.execute(
                "INSERT OR REPLACE INTO seed_conversations(id, norm, simhash_hex) VALUES (?, ?, ?)",
                (rec["id"], rec.get("norm") or rec["text"], simhash_to_hex(bits)),
            )
        self.conn.commit()

    def get_progress(self, category):
        row = self.conn.execute(
            "SELECT * FROM progress WHERE category = ?", (category,)
        ).fetchone()
        if row is None:
            return {
                "category": category,
                "tokens": 0,
                "accepted": 0,
                "rejected": 0,
                "requests": 0,
                "request_cursor": 0,
                "last_ts": None,
            }
        return dict(row)

    def get_all_progress(self):
        return {row["category"]: dict(row) for row in self.conn.execute("SELECT * FROM progress")}

    def seen(self, norm, simhash_bits):
        exact = self.conn.execute(
            "SELECT 1 FROM conversations WHERE norm = ? UNION ALL "
            "SELECT 1 FROM seed_conversations WHERE norm = ? LIMIT 1",
            (norm, norm),
        ).fetchone()
        if exact:
            return True

        rows = self.conn.execute(
            "SELECT norm, simhash_hex FROM conversations UNION ALL "
            "SELECT norm, simhash_hex FROM seed_conversations"
        ).fetchall()
        for row in rows:
            distance = hamming64(simhash_bits, simhash_from_hex(row["simhash_hex"]))
            if distance <= self.hamming_threshold:
                return True
            if distance <= self.hamming_threshold + 6:
                if jaccard_tokens(norm, row["norm"]) >= self.jaccard_threshold:
                    return True
        return False

    def add_conversation(self, record, accepted_path, category):
        if self.seen(record["norm"], int(record["simhash"])):
            return False

        self.conn.execute(
            "INSERT OR REPLACE INTO conversations("
            "id, category, norm, simhash_hex, tokens, model, request_id, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record["id"],
                category,
                record["norm"],
                record["simhash_hex"],
                int(record["tokens"]),
                record.get("model"),
                record.get("request_id"),
                now_iso(),
            ),
        )
        self.conn.commit()
        append_jsonl(accepted_path, record)
        return True

    def record_rejection(self, rejection, category, request_id):
        payload = dict(rejection)
        payload.update({"category": category, "request_id": request_id, "ts": now_iso()})
        log_path = Path(self.cfg["paths"]["logs_dir"]) / "rejections.jsonl"
        append_jsonl(log_path, payload)

    def advance_request(
        self,
        category,
        request_index,
        request_id,
        accepted_count,
        rejected_count,
        accepted_tokens,
        prompt_tokens,
        generated_tokens,
        model,
        status="ok",
        error=None,
    ):
        self.conn.execute(
            """
            UPDATE progress
            SET tokens = tokens + ?,
                accepted = accepted + ?,
                rejected = rejected + ?,
                requests = requests + 1,
                request_cursor = ?,
                last_ts = ?
            WHERE category = ?
            """,
            (
                int(accepted_tokens),
                int(accepted_count),
                int(rejected_count),
                int(request_index) + 1,
                now_iso(),
                category,
            ),
        )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO requests(
                id, category, request_index, status, accepted, rejected,
                generated_tokens, prompt_tokens, model, error, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                category,
                int(request_index),
                status,
                int(accepted_count),
                int(rejected_count),
                int(generated_tokens),
                int(prompt_tokens),
                model,
                error,
                now_iso(),
            ),
        )
        self.conn.commit()

    def category_tokens(self, category):
        return int(self.get_progress(category)["tokens"])

    def category_complete(self, cfg, category):
        target = int(cfg["categories"][category]["target_tokens"])
        return self.category_tokens(category) >= target

    def all_complete(self, cfg, categories):
        return all(self.category_complete(cfg, category) for category in categories)

    def next_category(self, cfg, categories, rng):
        candidates = [
            cat for cat in categories if not self.category_complete(cfg, cat)
        ]
        if not candidates:
            return None
        if cfg.get("generation", {}).get("category_selection") == "remaining_ratio":
            def score(cat):
                target = int(cfg["categories"][cat]["target_tokens"])
                remaining = max(0, target - self.category_tokens(cat))
                return remaining / target + rng.random() * 0.05

            return max(candidates, key=score)
        return rng.choice(candidates)

    def summary(self, cfg):
        progress = self.get_all_progress()
        rows = []
        for category, cat_cfg in cfg["categories"].items():
            p = progress.get(category, {})
            target = int(cat_cfg["target_tokens"])
            tokens = int(p.get("tokens", 0))
            rows.append(
                {
                    "category": category,
                    "label": cat_cfg.get("label", category),
                    "target": target,
                    "tokens": tokens,
                    "remaining": max(0, target - tokens),
                    "percent": round(100.0 * tokens / target, 2),
                    "accepted": int(p.get("accepted", 0)),
                    "rejected": int(p.get("rejected", 0)),
                    "requests": int(p.get("requests", 0)),
                }
            )
        return rows
