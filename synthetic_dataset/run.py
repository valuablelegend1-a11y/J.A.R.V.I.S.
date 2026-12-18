from __future__ import annotations

import argparse

from config import load_config
from generator import make_preview, run
from preflight import check


def main():
    parser = argparse.ArgumentParser(
        description="Generate original Jarvis-style conversations with a local Ollama teacher model."
    )
    parser.add_argument("--config")
    parser.add_argument("--category", help="Limit generation to one category")
    parser.add_argument("--max-requests", type=int, help="Stop after this many teacher requests")
    parser.add_argument("--model", help="Override ollama.model for this run")
    parser.add_argument("--dry-run", action="store_true", help="Print one generated prompt; do not call Ollama")
    parser.add_argument("--dry-run-index", type=int, default=0)
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg["ollama"]["model"] = args.model
    if args.max_requests is not None:
        cfg["generation"]["max_requests_per_run"] = args.max_requests

    if args.dry_run:
        preview = make_preview(
            cfg, category=args.category, index=args.dry_run_index, model=args.model
        )
        print("=== PARAMETERS ===")
        for key, value in preview["params"].items():
            print(f"{key}: {value}")
        print(f"examples_used: {preview['examples_used']}")
        print("\n=== SYSTEM PROMPT ===")
        print(preview["system_prompt"])
        print("\n=== REQUEST PROMPT ===")
        print(preview["request_prompt"])
        return

    if not args.skip_preflight:
        ok = check(cfg, skip_ollama=False)
        if not ok:
            raise SystemExit("Preflight failed. Fix the issues above, or use --dry-run.")

    categories = [args.category] if args.category else None
    run(cfg, categories=categories, max_requests=args.max_requests, model=args.model)


if __name__ == "__main__":
    main()
