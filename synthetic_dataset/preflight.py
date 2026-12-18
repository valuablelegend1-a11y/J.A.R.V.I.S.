from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import count_tokens, read_jsonl
from config import ensure_dirs, license_accepted, load_config, total_target
from ollama_client import OllamaClient, OllamaError


def check(cfg, skip_ollama=False):
    issues = []
    warnings = []
    ensure_dirs(cfg)

    try:
        count_tokens("preflight check", cfg["tokenizer"]["encoding"])
    except Exception as exc:
        issues.append(f"tokenizer unavailable: {exc}")

    if not Path(cfg["paths"]["seed_dataset"]).exists():
        issues.append(f"seed dataset missing: {cfg['paths']['seed_dataset']}")

    seed_path = Path(cfg["paths"]["seed_dir"]) / "seed_conversations.jsonl"
    if not seed_path.exists():
        issues.append(f"prepared seed missing: {seed_path}. Run: python prepare_seed.py")
    else:
        count = sum(1 for _ in read_jsonl(seed_path))
        if count == 0:
            issues.append(f"prepared seed is empty: {seed_path}")
        else:
            print(f"Prepared seed: {count} conversations")

    if total_target(cfg) <= 0:
        issues.append("total target token count must be positive")
    else:
        print(f"Target total: {total_target(cfg):,} accepted GPT-2 tokens")

    if not license_accepted(cfg):
        warnings.append(
            "Model license not marked accepted. Generation can run, but publish.py will refuse."
        )

    if skip_ollama:
        warnings.append("Ollama checks skipped")
    else:
        client = OllamaClient(cfg)
        try:
            client.check_server()
            models = client.list_models()
            print(f"Ollama: reachable; {len(models)} model(s) installed")
            if client.model not in models:
                issues.append(
                    f"model '{client.model}' not installed. Run: ollama pull {client.model}"
                )
            else:
                print(f"Teacher model: {client.model}")
            for fallback in cfg["ollama"].get("fallback_models", []):
                if fallback in models:
                    print(f"Fallback installed: {fallback}")
        except OllamaError as exc:
            issues.append(f"Ollama unreachable: {exc}")
            issues.append("Install Ollama from https://ollama.com then run: ollama pull " + cfg["ollama"]["model"])

    print("\nWarnings:")
    for warning in warnings or ["none"]:
        print(f"- {warning}")

    print("\nIssues:")
    for issue in issues or ["none"]:
        print(f"- {issue}")

    return len(issues) == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--skip-ollama", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ok = check(cfg, skip_ollama=args.skip_ollama)
    print("\nPREFLIGHT:", "READY" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
