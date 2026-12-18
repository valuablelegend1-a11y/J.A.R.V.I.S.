from __future__ import annotations

import random
import time
from pathlib import Path

from common import count_tokens, stable_hash
from config import category_names, ensure_dirs, license_accepted
from filters import parse_and_filter
from ollama_client import OllamaClient, OllamaError
from prompts import build_request_prompt, build_system_prompt, sample_params
from seed import load_seed
from store import Store


def _rng(cfg, category, index):
    return random.Random(f"{cfg['generation']['seed']}|{category}|{index}")


def _request_id(cfg, category, index, model):
    return stable_hash(f"{cfg['generation']['seed']}|{category}|{index}|{model}")


def _format_duration(seconds):
    if seconds is None:
        return "estimating"
    seconds = max(0, int(seconds))
    days, remainder = divmod(seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _progress_line(cfg, store, categories, total_requests, max_requests, elapsed, recent_samples):
    now = time.monotonic()

    if max_requests is not None:
        remaining = max(0, int(max_requests) - total_requests)
        rate = total_requests / elapsed if elapsed > 0 else 0.0
        eta = remaining / rate if rate > 0 else None
        rate_text = f"{rate:.2f} req/s" if rate > 0 else "estimating"
        remain_text = f"{remaining} req left"
    else:
        window = [(t, n) for t, n in recent_samples if now - t <= 1800][-20:]
        if len(window) >= 2:
            span = now - window[0][0]
            rate = sum(n for _, n in window) / span if span > 0 else 0.0
        elif window and elapsed > 0:
            rate = sum(n for _, n in window) / elapsed
        else:
            rate = 0.0
        remaining = sum(
            max(0, int(cfg["categories"][cat]["target_tokens"]) - store.category_tokens(cat))
            for cat in categories
        )
        eta = remaining / rate if rate > 0 else None
        rate_text = f"{rate:.1f} tok/s" if rate > 0 else "estimating"
        remain_text = f"{remaining:,} tok left"

    return (
        f"elapsed={_format_duration(elapsed)} "
        f"eta={_format_duration(eta)} "
        f"rate={rate_text} {remain_text}"
    )


def make_preview(cfg, category=None, index=0, model=None):
    ensure_dirs(cfg)
    categories = category_names(cfg)
    if category is None:
        category = categories[0]
    if category not in categories:
        raise ValueError(f"Unknown category: {category}")

    seed_records = load_seed(cfg)
    rng = _rng(cfg, category, index)
    params = sample_params(cfg, category, rng)
    request_prompt, examples = build_request_prompt(cfg, category, params, seed_records, rng)

    return {
        "category": category,
        "index": index,
        "model": model or cfg["ollama"]["model"],
        "params": params,
        "examples_used": len(examples),
        "system_prompt": build_system_prompt(cfg),
        "request_prompt": request_prompt,
    }


def run(cfg, categories=None, max_requests=None, model=None):
    ensure_dirs(cfg)
    categories = list(categories or category_names(cfg))
    unknown = [c for c in categories if c not in cfg["categories"]]
    if unknown:
        raise ValueError(f"Unknown categories: {', '.join(unknown)}")

    store = Store(cfg)
    store.init_progress(categories)
    seed_records = load_seed(cfg)
    client = OllamaClient(cfg, model=model)
    system_prompt = build_system_prompt(cfg)

    gen = cfg["generation"]
    encoding = cfg["tokenizer"]["encoding"]
    accepted_dir = Path(cfg["paths"]["output_dir"]) / "accepted"
    accepted_dir.mkdir(parents=True, exist_ok=True)

    if max_requests is None:
        max_requests = gen.get("max_requests_per_run")
    no_accept_limit = int(gen.get("max_requests_without_accept", 25))
    stop_when_done = bool(gen.get("stop_when_targets_met", True))
    retry_backoff = float(cfg["ollama"].get("retry_backoff_seconds", 3))

    if not license_accepted(cfg):
        print("WARNING: license.accepted_for_training is false. Generation will run, but publish.py will refuse to publish.")

    print(f"Teacher model: {client.model}")
    print(f"Seed examples available: {len(seed_records)}")
    print(f"Targets: {', '.join(categories)}")
    print("-" * 72)
    print("ETA appears after the first completed request.")

    start = time.monotonic()
    recent_samples = []
    total_requests = 0
    since_accept = 0

    while True:
        if max_requests is not None and total_requests >= int(max_requests):
            print(f"Stopping: max_requests={max_requests} reached")
            break
        if stop_when_done and store.all_complete(cfg, categories):
            print("Stopping: all selected category targets met")
            break
        if since_accept >= no_accept_limit:
            print(f"Stopping: {no_accept_limit} requests produced no accepted conversations")
            break

        selector_rng = random.Random(f"selector|{gen['seed']}|{total_requests}")
        category = store.next_category(cfg, categories, selector_rng)
        if category is None:
            print("Stopping: no incomplete categories remain")
            break

        progress = store.get_progress(category)
        index = int(progress["request_cursor"])
        rng = _rng(cfg, category, index)
        params = sample_params(cfg, category, rng)
        request_prompt, _examples = build_request_prompt(
            cfg, category, params, seed_records, rng
        )
        request_id = _request_id(cfg, category, index, client.model)

        print(
            f"[{total_requests + 1}] {category} req#{index} "
            f"topic='{params['topic']}' turns={params['turn_count']} "
            f"convs={params['conversation_count']}"
        )

        try:
            response = client.generate(system_prompt, request_prompt)
        except OllamaError as exc:
            print(f"  model error: {exc}")
            store.record_rejection(
                {"reason": "model_error", "preview": str(exc)[:300]}, category, request_id
            )
            store.advance_request(
                category,
                index,
                request_id,
                accepted_count=0,
                rejected_count=0,
                accepted_tokens=0,
                prompt_tokens=0,
                generated_tokens=0,
                model=client.model,
                status="error",
                error=str(exc)[:1000],
            )
            total_requests += 1
            since_accept += 1
            now = time.monotonic()
            recent_samples.append((now, 0))
            print(
                "  "
                + _progress_line(
                    cfg, store, categories, total_requests, max_requests,
                    now - start, recent_samples
                )
            )
            time.sleep(retry_backoff)
            continue

        content = response["content"]
        stats = response.get("stats", {})
        prompt_tokens = int(stats.get("prompt_eval_count") or count_tokens(request_prompt, encoding))
        generated_tokens = int(stats.get("eval_count") or count_tokens(content, encoding))

        accepted_records, rejections = parse_and_filter(
            content, cfg, category, request_id, client.model
        )

        accepted_path = accepted_dir / f"{category}.jsonl"
        accepted_count = 0
        accepted_tokens = 0

        for record in accepted_records:
            if store.add_conversation(record, accepted_path, category):
                accepted_count += 1
                accepted_tokens += int(record["tokens"])
            else:
                store.record_rejection(
                    {
                        "reason": "duplicate_or_near_duplicate",
                        "preview": record["text"][:300],
                    },
                    category,
                    request_id,
                )

        for rejection in rejections:
            store.record_rejection(rejection, category, request_id)

        store.advance_request(
            category,
            index,
            request_id,
            accepted_count=accepted_count,
            rejected_count=len(rejections) + (len(accepted_records) - accepted_count),
            accepted_tokens=accepted_tokens,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            model=client.model,
            status="ok",
        )

        total_requests += 1
        since_accept = 0 if accepted_count else since_accept + 1

        current = store.category_tokens(category)
        target = int(cfg["categories"][category]["target_tokens"])
        print(
            f"  accepted={accepted_count} rejected={len(rejections)} "
            f"tokens=+{accepted_tokens:,} category={current:,}/{target:,}"
        )
        now = time.monotonic()
        recent_samples.append((now, accepted_tokens))
        print(
            "  "
            + _progress_line(
                cfg, store, categories, total_requests, max_requests,
                now - start, recent_samples
            )
        )

    print("-" * 72)
    print(f"Elapsed: {_format_duration(time.monotonic() - start)}")
    for row in store.summary(cfg):
        if row["category"] in categories:
            print(
                f"{row['label']}: {row['tokens']:,}/{row['target']:,} "
                f"({row['percent']}%) accepted={row['accepted']} rejected={row['rejected']}"
            )
    print(f"Requests this run: {total_requests}")
    return store.summary(cfg)
