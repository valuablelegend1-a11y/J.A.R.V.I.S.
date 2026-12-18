from __future__ import annotations

from pathlib import Path

from common import PIPELINE_ROOT, load_json, resolve_path

DEFAULT_CONFIG_PATH = PIPELINE_ROOT / "config.json"


def load_config(path=None):
    config_path = Path(path).resolve() if path else DEFAULT_CONFIG_PATH
    cfg = load_json(config_path)
    cfg["_config_path"] = str(config_path)

    for key, value in list(cfg.get("paths", {}).items()):
        cfg["paths"][key] = str(resolve_path(value, PIPELINE_ROOT))

    validate_config(cfg)
    return cfg


def validate_config(cfg):
    errors = []

    if not cfg.get("ollama", {}).get("model"):
        errors.append("ollama.model is required")
    if not str(cfg.get("ollama", {}).get("base_url", "")).startswith(("http://", "https://")):
        errors.append("ollama.base_url must be http:// or https://")

    categories = cfg.get("categories") or {}
    if not categories:
        errors.append("categories is empty")
    for name, cat in categories.items():
        if not cat.get("target_tokens") or int(cat["target_tokens"]) <= 0:
            errors.append(f"categories.{name}.target_tokens must be positive")
        if not cat.get("topics"):
            errors.append(f"categories.{name}.topics must not be empty")

    gen = cfg.get("generation") or {}
    for key in ("conversations_per_request", "turns_per_conversation", "examples_per_request"):
        value = gen.get(key)
        if not (isinstance(value, list) and len(value) == 2 and value[0] <= value[1]):
            errors.append(f"generation.{key} must be [min, max]")

    filt = cfg.get("filtering") or {}
    if filt.get("min_conversation_tokens", 0) >= filt.get("max_conversation_tokens", 1):
        errors.append("filtering max_conversation_tokens must exceed min_conversation_tokens")
    if filt.get("min_chars_per_turn", 0) >= filt.get("max_chars_per_turn", 1):
        errors.append("filtering max_chars_per_turn must exceed min_chars_per_turn")

    if errors:
        raise ValueError("Invalid config:\n- " + "\n- ".join(errors))
    return True


def ensure_dirs(cfg):
    paths = cfg["paths"]
    dirs = [
        paths["seed_dir"],
        paths["state_dir"],
        paths["output_dir"],
        str(Path(paths["output_dir"]) / "accepted"),
        str(Path(paths["output_dir"]) / "logs"),
        paths["logs_dir"],
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def category_names(cfg):
    return list(cfg["categories"].keys())


def category_target(cfg, category):
    return int(cfg["categories"][category]["target_tokens"])


def total_target(cfg):
    return sum(int(c["target_tokens"]) for c in cfg["categories"].values())


def license_accepted(cfg):
    return bool(cfg.get("license", {}).get("accepted_for_training", False))
