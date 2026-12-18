from __future__ import annotations

import argparse

from config import category_names, ensure_dirs, load_config
from seed import prepare_seed
from store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    records, stats = prepare_seed(cfg)

    store = Store(cfg)
    store.init_progress(category_names(cfg))
    store.replace_seed(records)

    print(f"Prepared {stats['conversations']} seed conversations")
    print(f"Seed turns: {stats['turns']}")
    print(f"Seed tokens ({stats['tokenizer']}): {stats['tokens']:,}")
    print(f"Seed file: {cfg['paths']['seed_dir']}/seed_conversations.jsonl")
    print("Progress database initialized. Ready for generation.")


if __name__ == "__main__":
    main()
