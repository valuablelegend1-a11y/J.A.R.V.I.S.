import os

import torch
import tiktoken

from model.model import GPTConfig, GPT

ENCODER = None


def _resolve_device(device=None):
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_checkpoint(checkpoint_path=None):
    project_root = os.path.dirname(os.path.abspath(__file__))
    # Prefer the custom Jarvis model. Do not choose by mtime: a newer
    # GPT-2 Medium fine-tune in out-jarvis must not silently replace it.
    candidates = [
        checkpoint_path,
        os.environ.get("JARVIS_CHECKPOINT"),
        os.path.join(project_root, "ckpt.pt"),
        os.path.join(project_root, "nanoGPT", "out-jarvis", "ckpt.pt"),
        os.path.join(project_root, "out-jarvis", "ckpt.pt"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    searched = ", ".join(path for path in candidates if path)
    raise FileNotFoundError(f"Could not find a Jarvis checkpoint. Searched: {searched}")


def load_model(checkpoint_path=None, device=None):
    device = _resolve_device(device)
    checkpoint_path = _resolve_checkpoint(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = GPTConfig(**checkpoint["model_args"])
    model = GPT(config)
    state_dict = checkpoint["model"]
    unwanted = "_orig_mod."
    for key in list(state_dict.keys()):
        if key.startswith(unwanted):
            state_dict[key[len(unwanted):]] = state_dict.pop(key)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Jarvis model loaded from {checkpoint_path} on {device}. Parameters: {params:.2f}M")
    return model


def generate_response(model, prompt, device=None, max_tokens=60, temperature=0.55, top_k=30):
    global ENCODER
    if device is None:
        device = next(model.parameters()).device
    if ENCODER is None:
        ENCODER = tiktoken.get_encoding("gpt2")
    tokens = ENCODER.encode_ordinary(prompt)
    original_tokens = tokens
    block_size = getattr(model.config, "block_size", None)
    if block_size and len(tokens) > block_size:
        tokens = tokens[-block_size:]
    input_len = len(tokens)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        output = model.generate(x, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)
    generated_tokens = output[0].tolist()[input_len:]
    decoded = ENCODER.decode(generated_tokens)
    return extract_response(decoded)


def extract_response(text):
    response = text
    lowered = response.lower()
    for marker in ["<|jarvis|>", "jarvis:"]:
        if marker in lowered:
            index = lowered.find(marker)
            response = response[index + len(marker):]
            lowered = response.lower()
    for stop in ["<|end|>", "<|user|>", "<|system|>", "end|", "user|", "jarvis|"]:
        if stop in response:
            response = response.split(stop, 1)[0]
    for tag in ["<|jarvis|>", "<|end|>", "<|user|>", "<|system|>", "<|", "|>", "<|>", "end|", "user|", "jarvis|"]:
        response = response.replace(tag, "")
    return response.strip()
