from __future__ import annotations

import argparse

from config import category_names, load_config
from store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    store = Store(cfg)
    store.init_progress(category_names(cfg))
    rows = store.summary(cfg)

    print(f"{'Category':<26} {'Tokens':>12} {'Target':>12} {'%':>7} {'OK':>7} {'Reject':>7} {'Req':>6}")
    print("-" * 82)
    total_tokens = total_target = total_ok = total_reject = total_req = 0
    for row in rows:
        print(
            f"{row['label'][:25]:<26} {row['tokens']:>12,} {row['target']:>12,} "
            f"{row['percent']:>7} {row['accepted']:>7} {row['rejected']:>7} {row['requests']:>6}"
        )
        total_tokens += row["tokens"]
        total_target += row["target"]
        total_ok += row["accepted"]
        total_reject += row["rejected"]
        total_req += row["requests"]
    print("-" * 82)
    print(
        f"{'TOTAL':<26} {total_tokens:>12,} {total_target:>12,} "
        f"{(100.0 * total_tokens / total_target if total_target else 0):>7.2f} "
        f"{total_ok:>7} {total_reject:>7} {total_req:>6}"
    )


if __name__ == "__main__":
    main()
