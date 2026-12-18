# J.A.R.V.I.S.

A local, voice-first desktop assistant built around a small custom GPT model (nanoGPT), a Python tool/command layer, and optional ARC-Insight glasses integration.

This repo contains the **Jarvis desktop/brain side**: wake-word voice loop, model loading/generation, tool routing, memory, dataset building, synthetic data generation, and nanoGPT training config.  
ARC-Insight firmware/glasses transport lives in its own repo.

## What Jarvis does

- **Voice loop (`main.py`)**: listens for the `jarvis` wake word (speech or typed/UI input), routes commands, and speaks replies.
- **Assistant core (`jarvis_core/assistant.py`)**: loads the local model, keeps short conversation history, routes tool commands first, then falls back to canned responses or the GPT model.
- **Tool routing (`jarvis_core/tool_registry.py`, `jarvis_core/command_tools.py`)**: deterministic Python tools for things like time/date, timers/reminders, memory, web/project actions, screenshots, system info, etc. Tool results are grounded; the model is used for style/personality when no tool owns the request.
- **Local model (`jarvis_model.py`, `model/`, `nanoGPT/`)**: custom GPT trained from scratch with nanoGPT (not a GPT-2 fine-tune). The loader prefers the local custom checkpoint.
- **Memory (`jarvis_core/memory.py`, `jarvis_core/sequence_memory.py`)**: stores remembered facts/preferences and simple sequences locally.
- **Data generation (`generate.py`, `data/jarvis/`, `synthetic_dataset/`)**: builds a clean Jarvis dialogue dataset and can expand it with a local Ollama teacher model.

## Architecture

```text
Mic / typed input / UI input
        |
        v
main.py  (wake word "jarvis", speech recognition, TTS)
        |
        v
jarvis_core/assistant.py
  - normalize prompt
  - add context/history
  - route_tool()  ------------------------------.
        |                                       |
        | no tool match                         | tool match
        v                                       v
canned response / Jarvis GPT            jarvis_core/command_tools.py
(jarvis_model.py + nanoGPT model)       deterministic Python result
        |                                       |
        '-------------------+-------------------'
                            v
                    spoken + console reply
```

### Key files

| Path | Purpose |
|---|---|
| `main.py` | Entry point. Wake word loop, mic/typed/UI input, TTS, optional ARC-Insight bridge hookup. |
| `jarvis.py` | Small launcher. |
| `jarvis_model.py` | Loads checkpoint, generates text, strips dialogue markers from model output. |
| `jarvis_core/assistant.py` | Main response pipeline and prompt/context handling. |
| `jarvis_core/tool_registry.py` | Ordered tool registry; first matching tool wins. |
| `jarvis_core/command_tools.py` | Tool implementations (system/web/files/memory/reminders/etc.). |
| `jarvis_core/audio.py` | Local TTS playback (edge-tts + ffmpeg/pygame). |
| `jarvis_core/memory.py` | Persistent memory store. |
| `generate.py` | Builds/cleans `data/jarvis/input.txt` from source conversations. |
| `nanoGPT/` | Training/sampling code and Jarvis training config. |
| `synthetic_dataset/` | Local Ollama-based synthetic conversation generator/filter/publisher. |

## Model format

Jarvis is trained on plain dialogue blocks:

```text
<|user|> hello jarvis
<|jarvis|> Hello, Sir. Systems are ready.
<|end|>
```

The model learns the Jarvis voice/style from these examples.  
Runtime tool facts (time, weather, files, system state, etc.) should come from Python tools, not from model guesses.

## Setup

### Python

Use a Python 3.11+ environment (project was developed/tested with Python 3.11).

Install the packages you need for the parts you run. Common ones:

```powershell
pip install torch numpy tiktoken speechrecognition pyspellchecker edge-tts pygame psutil requests pillow pyautogui
```

For synthetic data generation:

```powershell
cd synthetic_dataset
pip install -r requirements.txt
```

Notes:
- `main.py` uses Windows microphone/console APIs (`msvcrt`) and local audio playback.
- `edge-tts` requires network access for TTS.
- Some tools require optional local apps/services (Ollama, ffmpeg, WhatsApp desktop, etc.).

## Running Jarvis

```powershell
cd J.A.R.V.I.S
python main.py
```

Then say or type:

```text
jarvis, what time is it?
```

The model loader looks for a checkpoint in this order:
1. explicit `checkpoint_path`
2. `JARVIS_CHECKPOINT` env var
3. `./ckpt.pt`
4. `./nanoGPT/out-jarvis/ckpt.pt`
5. `./out-jarvis/ckpt.pt`

Place your trained custom checkpoint as `ckpt.pt` in the repo root (or point `JARVIS_CHECKPOINT` to it).

## Training

Jarvis uses a custom nanoGPT model trained from scratch.

### 1. Build the dataset

```powershell
python generate.py
python nanoGPT/data/jarvis/prepare.py
```

This creates/refreshes:
- `data/jarvis/input.txt` (cleaned training text)
- `nanoGPT/data/jarvis/train.bin`, `val.bin`
- `nanoGPT/data/jarvis/train_labels.bin`, `val_labels.bin`

### 2. Train

```powershell
cd nanoGPT
python train.py config/train_jarvis.py
```

Current training config (`nanoGPT/config/train_jarvis.py`) is set for a ~51M-parameter scratch model:

- `init_from = 'scratch'`
- `n_layer=8, n_head=8, n_embd=512, block_size=512`
- `vocab_size=50304` (GPT-2 BPE)
- `batch_size=8`, `gradient_accumulation_steps=8` (effective 65,536 tokens/iter)
- `max_iters=4000`, cosine LR decay

The training script saves the **best validation-loss checkpoint** as `ckpt.pt` in the output directory (and keeps the last non-best as `ckpt_last.pt` when `always_save_checkpoint=True`).

### 3. Use the trained checkpoint

```powershell
copy nanoGPT\out-jarvis\ckpt.pt ..\ckpt.pt
```

### 4. Quick sample

```powershell
cd nanoGPT
python sample.py --out_dir=out-jarvis --start="<|user|> Hello Jarvis`n<|jarvis|> " --num_samples=3 --max_new_tokens=120
```

## Data generation

### Source dataset

`generate.py` reads:
- existing `data/jarvis/input.txt` (if present)
- `data/jarvis/personal.txt`
- all `*.txt` / `*.jsonl` files under `data/jarvis/sources/`

It normalizes, validates, dedupes, and writes a shuffled training file to `data/jarvis/input.txt`.

Supported JSONL message format:

```json
{"messages":[{"role":"user","text":"..."},{"role":"jarvis","text":"..."}]}
```

Also accepted: `turns`/`conversation`, `from`/`speaker`, `content`/`value`, and roles `human`/`assistant`/`bot`.

### Synthetic dataset pipeline

`synthetic_dataset/` generates *new original* Jarvis-style conversations with a local Ollama teacher model.

Pipeline properties:
- uses the existing dataset as seed/style reference (does not scrap it)
- shows 5?8 relevant seed examples per request (not the whole corpus)
- filters formatting leaks, reasoning tags, fake tool claims, duplicate/near-duplicate content, weak coherence, and bad lengths
- counts accepted tokens with the real GPT-2 tokenizer
- saves progress continuously (SQLite) so runs can resume
- publishes accepted output to `data/jarvis/sources/synthetic_generated.jsonl`

Typical flow:

```powershell
cd synthetic_dataset
pip install -r requirements.txt
python prepare_seed.py
python preflight.py
python run.py --dry-run
python run.py --max-requests 5 --category everyday
python run.py                  # full run, resumable
python status.py
python publish.py
cd ..
python generate.py
python nanoGPT/data/jarvis/prepare.py
```

Before publishing, verify the teacher model license/terms for your use case and set `license.accepted_for_training` in `synthetic_dataset/config.json` (or pass `--license-ok`).

## Repo notes

- Large/local artifacts are ignored by `.gitignore` (checkpoints, bins, DBs, runtime state, caches).
- `config/contacts.json` is intentionally local-only (not committed).
- Face recognition / personal contact data is intentionally excluded.
- ARC-Insight glasses firmware/protocol code is maintained separately; this repo only keeps optional bridge integration points.

## Safety / behavior notes

- Tool commands should be preferred for factual/system actions.
- The model is for Jarvis-style dialogue, not authoritative real-world state.
- Do not commit personal memory, contacts, face data, or generated runtime artifacts.
