from __future__ import annotations

from pathlib import Path

from common import PIPELINE_ROOT
from seed import select_examples

PROMPTS_DIR = PIPELINE_ROOT / "prompts"


def _read(name):
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def build_system_prompt(cfg):
    return _read("system.md")


def sample_params(cfg, category, rng):
    gen = cfg["generation"]
    cat = cfg["categories"][category]

    return {
        "conversation_count": rng.randint(*gen["conversations_per_request"]),
        "turn_count": rng.randint(*gen["turns_per_conversation"]),
        "example_count": rng.randint(*gen["examples_per_request"]),
        "topic": rng.choice(cat.get("topics") or ["open conversation"]),
        "scenario": rng.choice(cat.get("scenarios") or gen["global_scenarios"]),
        "mood": rng.choice(cat.get("moods") or gen["global_moods"]),
        "complexity": rng.choice(cat.get("complexity") or gen["global_complexity"]),
        "humor": rng.choice(cat.get("humor") or gen["global_humor"]),
    }


def build_request_prompt(cfg, category, params, seed_records, rng):
    cat = cfg["categories"][category]
    examples = select_examples(seed_records, cat, params["example_count"], rng)
    examples_text = "\n\n".join(rec["text"] for rec in examples) or "(no seed examples available)"

    template = _read("request_template.md")
    values = {
        "conversation_count": params["conversation_count"],
        "category_label": cat.get("label", category),
        "topic": params["topic"],
        "scenario": params["scenario"],
        "mood": params["mood"],
        "complexity": params["complexity"],
        "humor": params["humor"],
        "turn_count": params["turn_count"],
        "category_notes": cat.get("notes", ""),
        "examples": examples_text,
    }
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template, examples
