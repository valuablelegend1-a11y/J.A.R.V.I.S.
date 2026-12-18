# Jarvis training data sources

Drop extra conversation data here, then run `python generate.py` from the repo root.

## Supported formats

### 1) JSONL (recommended)
One conversation per line:

{"messages":[{"role":"user","text":"..."},{"role":"jarvis","text":"..."},{"role":"user","text":"..."},{"role":"jarvis","text":"..."}],"tags":["movie_style"]}

Roles accepted: `user`/`human`, `jarvis`/`assistant`.
Also accepted: `turns` instead of `messages`, `content` instead of `text`.

### 2) Plain text blocks
Use the same format as `data/jarvis/input.txt`:

<|user|> ...
<|jarvis|> ...
<|user|> ...
<|jarvis|> ...
<|end|>

## Quality rules (important)
- Genuine back-and-forth conversations only (user/jarvis alternating).
- Keep Jarvis helpful, clear, and a bit dry/sarcastic.
- No system/tool traces (`I should`, `tool_executed`, etc.).
- Movie-inspired is good; do not paste copyrighted scripts/quote dumps you cannot redistribute.
- Real everyday conversations with you are high value.

`README*.md` files in this folder are ignored by the builder.
