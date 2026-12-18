from pathlib import Path
import random
import re

import numpy as np
import tiktoken


DATA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DATA_DIR.parents[2]
input_file_path = PROJECT_ROOT / "data" / "jarvis" / "input.txt"
if not input_file_path.exists():
    input_file_path = DATA_DIR / "input.txt"


def split_turns(block):
    pattern = re.compile(r"(<\|user\|>|<\|jarvis\|>)\s*(.*?)(?=<\|user\|>|<\|jarvis\|>|\Z)", re.DOTALL)
    turns = []
    for role, text in pattern.findall(block):
        cleaned = " ".join(text.split())
        if cleaned:
            turns.append((role, cleaned))
    return turns


with input_file_path.open("r", encoding="utf-8") as file:
    raw_data = file.read()

examples = [example.strip() for example in raw_data.split("<|end|>") if example.strip()]
random.Random(42).shuffle(examples)

enc = tiktoken.get_encoding("gpt2")
all_tokens = []
all_labels = []
kept_examples = 0

for example in examples:
    turns = split_turns(example)
    if not turns or not any(role == "<|jarvis|>" for role, _ in turns):
        continue

    kept_examples += 1
    for role, text in turns:
        prefix = f"{role} "
        suffix = "\n"
        prefix_tokens = enc.encode(prefix)
        text_tokens = enc.encode(text)
        suffix_tokens = enc.encode(suffix)

        all_tokens.extend(prefix_tokens + text_tokens + suffix_tokens)
        if role == "<|jarvis|>":
            all_labels.extend([-1] * len(prefix_tokens) + text_tokens + suffix_tokens)
        else:
            all_labels.extend([-1] * (len(prefix_tokens) + len(text_tokens) + len(suffix_tokens)))

    end_tokens = enc.encode("<|end|>\n\n")
    all_tokens.extend(end_tokens)
    all_labels.extend(end_tokens)

data = enc.decode(all_tokens)

print(f"Dataset has {kept_examples:,} conversations")
print(f"Dataset has {len(data):,} characters")
print(f"Dataset has {len(all_tokens):,} tokens")

split = int(len(all_tokens) * 0.9)
train_tokens = all_tokens[:split]
val_tokens = all_tokens[split:]
train_labels = all_labels[:split]
val_labels = all_labels[split:]

print(f"Train tokens: {len(train_tokens):,}")
print(f"Val tokens: {len(val_tokens):,}")

np.array(train_tokens, dtype=np.uint16).tofile(DATA_DIR / "train.bin")
np.array(val_tokens, dtype=np.uint16).tofile(DATA_DIR / "val.bin")
np.array(train_labels, dtype=np.int32).tofile(DATA_DIR / "train_labels.bin")
np.array(val_labels, dtype=np.int32).tofile(DATA_DIR / "val_labels.bin")

print("Done. train/val token and assistant-label files created in nanoGPT/data/jarvis.")
