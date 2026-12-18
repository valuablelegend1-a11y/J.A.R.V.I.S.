from __future__ import annotations

import argparse
from pathlib import Path

from common import count_tokens, now_iso, read_jsonl, write_json, write_jsonl
from config import license_accepted, load_config
from filters import validate_turns


def main():
    parser = argparse.ArgumentParser(
        description="Publish accepted synthetic conversations into data/jarvis/sources."
    )
    parser.add_argument("--config")
    parser.add_argument(
        "--license-ok",
        action="store_true",
        help="Confirm once that the teacher model license allows synthetic training data.",
    )
    parser.add_argument("--category", help="Publish only one category")
    parser.add_argument("--limit-tokens", type=int, help="Publish at most this many GPT-2 tokens")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not license_accepted(cfg) and not args.license_ok:
        raise SystemExit(
            "License not accepted. Check the model license, then set "
            "license.accepted_for_training=true in config.json or pass --license-ok."
        )

    accepted_dir = Path(cfg["paths"]["output_dir"]) / "accepted"
    files = sorted(accepted_dir.glob("*.jsonl"))
    if args.category:
        files = [accepted_dir / f"{args.category}.jsonl"]
    files = [p for p in files if p.exists()]
    if not files:
        raise SystemExit(f"No accepted conversations found in {accepted_dir}")

    records = []
    for path in files:
        records.extend(read_jsonl(path))

    seen = set()
    unique = []
    dropped_invalid = 0
    for rec in records:
        turns = rec.get("turns") or []
        ok, _reason = validate_turns(turns, cfg)
        if not ok:
            dropped_invalid += 1
            continue
        key = rec.get("norm") or rec.get("id")
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)

    unique.sort(key=lambda r: (r.get("category", ""), r.get("id", "")))

    selected = []
    tokens = 0
    for rec in unique:
        n = int(rec.get("tokens") or count_tokens(rec["text"], cfg["tokenizer"]["encoding"]))
        if args.limit_tokens and tokens + n > args.limit_tokens:
            break
        selected.append(rec)
        tokens += n

    output_path = Path(cfg["paths"]["publish_target"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def source_line(rec):
        return {
            "messages": [
                {"role": t["role"], "text": t["text"]} for t in rec["turns"]
            ],
            "tags": list(rec.get("tags", [])) + ["synthetic_generated"],
            "source": f"synthetic_dataset:{rec.get('model', 'unknown')}",
        }

    write_jsonl(output_path, (source_line(rec) for rec in selected))

    by_category = {}
    for rec in selected:
        cat = rec.get("category", "unknown")
        by_category[cat] = by_category.get(cat, 0) + 1

    stats = {
        "published_at": now_iso(),
        "output": str(output_path),
        "conversations": len(selected),
        "tokens": tokens,
        "by_category": by_category,
        "dropped_invalid": dropped_invalid,
        "limit_tokens": args.limit_tokens,
        "license_ok": True,
    }
    stats_path = Path(cfg["paths"]["output_dir"]) / "publish_stats.json"
    write_json(stats_path, stats)

    print(f"Published {len(selected)} conversations ({tokens:,} GPT-2 tokens)")
    print(f"Source file: {output_path}")
    print(f"Stats: {stats_path}")
    print("Next, from the J.A.R.V.I.S folder, run: python generate.py")


if __name__ == "__main__":
    main()
