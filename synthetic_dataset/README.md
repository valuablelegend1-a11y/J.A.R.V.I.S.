# Jarvis synthetic dataset pipeline

This folder generates **new original Jarvis-style conversations** with a local Ollama teacher model, filters them hard, and publishes only clean results into the existing dataset builder.

It does **not** train the 50M model. It only builds data.

## Core principles

- The current dataset is **not scrapped**. `data/jarvis/input.txt` is imported as the seed/gold style reference.
- Each teacher request sees **5–8 relevant seed conversations**, not the whole corpus.
- Generated conversations must be genuine back-and-forth exchanges: `user -> jarvis -> user -> jarvis`.
- Jarvis keeps: British professionalism, dry wit, subtle sarcasm, engineering intelligence, philosophical/theological awareness, honest self-awareness as a program, and context-dependent natural conversation.
- No fake tool results, no reasoning tags, no other AI identities, no copyrighted movie quotes.
- Every accepted conversation is counted with the **actual GPT-2 BPE tokenizer** used by nanoGPT.
- Exact and near duplicates are rejected against both the seed set and already accepted generated data.
- Progress is saved continuously in SQLite. Rerunning `python run.py` resumes automatically.

## Folder structure

```text
synthetic_dataset/
  config.json                  # all targets, model settings, categories, filters
  requirements.txt             # only tiktoken is required; Ollama is installed separately
  prompts/
    system.md                  # Jarvis personality / hard output rules
    request_template.md        # per-request prompt template
  seed/                        # prepared seed conversations + stats (created by prepare_seed.py)
  state/
    pipeline.sqlite3           # progress, dedupe hashes, request log
  output/
    accepted/<category>.jsonl  # accepted conversations, append-only
    publish_stats.json         # written by publish.py
  logs/
    rejections.jsonl           # rejected samples with reasons
  config.py common.py seed.py prompts.py filters.py
  ollama_client.py store.py generator.py
  preflight.py prepare_seed.py run.py status.py publish.py
```

## One-time setup

From `C:\Users\jadon\Desktop\J.A.R.V.I.S`:

```powershell
cd synthetic_dataset
python -m pip install -r requirements.txt
```

Ollama is **not currently on PATH**, so install it from <https://ollama.com> first. Then pull the teacher model:

```powershell
ollama pull qwen3:8b
```

Check the model license before using generated data for training. Then set this in `config.json`:

```json
"license": {
  "accepted_for_training": true,
  "note": "Verified qwen3:8b license permits synthetic training-data use."
}
```

`publish.py` refuses to publish while `accepted_for_training` is `false`.

Prepare the seed set from the current dataset:

```powershell
python prepare_seed.py
python preflight.py
```

`preflight.py` checks config, tokenizer, seed data, Ollama reachability, and installed models.

## Safe preview before generating

This prints one full prompt without calling Ollama or changing state:

```powershell
python run.py --dry-run
```

Preview a specific category:

```powershell
python run.py --dry-run --category engineering
```

## Pilot run

Start small and inspect quality first:

```powershell
python run.py --max-requests 5 --category everyday
python status.py
```

Review:

```text
output/accepted/everyday.jsonl
logs/rejections.jsonl
```

If quality looks good, run the full pipeline:

```powershell
python run.py
```

It resumes automatically after interruption. Just run `python run.py` again.

## Publish into the main dataset

Publishing writes a source file here:

```text
C:\Users\jadon\Desktop\J.A.R.V.I.S\data\jarvis\sources\synthetic_generated.jsonl
```

Command:

```powershell
python publish.py
```

Then rebuild the main dataset from the project root:

```powershell
cd ..
python generate.py
```

For a smaller pilot publish:

```powershell
python publish.py --category everyday --limit-tokens 20000
```

Useful status command at any time:

```powershell
python status.py
```

## Token targets

| Category | Target accepted GPT-2 tokens |
|---|---:|
| Everyday conversations | 300,000 |
| Personal conversations | 250,000 |
| Humor and sarcasm | 200,000 |
| Engineering | 250,000 |
| Philosophy and theology | 150,000 |
| Emotional intelligence | 150,000 |
| Assistant interactions | 200,000 |
| Contextual reasoning | 250,000 |
| Identity and purpose | 150,000 |
| Miscellaneous | 100,000 |
| **Total** | **2,000,000** |

These are accepted tokens after filtering, not raw teacher output.

## Approximate runtime

With an RTX 5060 Laptop 8GB and `qwen3:8b` Q4:

- 5-request pilot: roughly **5–15 minutes**, plus first-load time.
- Full 2M accepted tokens: roughly **1–3 days** wall-clock, possibly up to 4 days if filters reject heavily or conversations run long.
- CPU-only generation: likely **several days to weeks**.

The pipeline writes after every request, so long runs are safe to stop and resume.

## Tuning

Most useful knobs are in `config.json`:

- `ollama.model` — change teacher model.
- `ollama.options.temperature` — lower for consistency, higher for variety.
- `generation.conversations_per_request` — how many conversations the teacher produces per call.
- `generation.turns_per_conversation` — conversation length.
- `generation.examples_per_request` — how many seed examples are shown.
- `filtering.*` — strictness of dedupe, coherence, repetition, and leaking checks.
- `categories.<name>.target_tokens` — category targets.

If too much gets rejected, inspect `logs/rejections.jsonl` before loosening filters.
