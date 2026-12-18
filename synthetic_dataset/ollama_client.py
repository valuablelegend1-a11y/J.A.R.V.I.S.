from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, cfg, model=None):
        ollama = cfg["ollama"]
        self.base_url = str(ollama["base_url"]).rstrip("/")
        self.model = model or ollama["model"]
        self.connect_timeout = float(ollama.get("connect_timeout_seconds", 10))
        self.request_timeout = float(ollama.get("request_timeout_seconds", 600))
        self.max_retries = int(ollama.get("max_retries", 4))
        self.backoff = float(ollama.get("retry_backoff_seconds", 3))
        self.options = dict(ollama.get("options", {}))

    def _url(self, path):
        return f"{self.base_url}{path}"

    def _request_json(self, path, payload=None, method="GET", timeout=None):
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self._url(path),
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        limit = timeout or self.request_timeout
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=limit) as response:
                    body = response.read().decode("utf-8", errors="replace")
                return json.loads(body)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code in (400, 401, 403, 404, 422):
                    raise OllamaError(f"Ollama HTTP {exc.code}: {body}") from exc
                last_error = f"HTTP {exc.code}: {body}"
            except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
                last_error = str(exc)
            except json.JSONDecodeError as exc:
                raise OllamaError(f"Invalid JSON from Ollama: {exc}") from exc

            if attempt < self.max_retries:
                time.sleep(self.backoff * attempt)

        raise OllamaError(f"Ollama request failed after {self.max_retries} attempts: {last_error}")

    def list_models(self):
        data = self._request_json("/api/tags", timeout=self.connect_timeout)
        return [m.get("name", "") for m in data.get("models", [])]

    def check_server(self):
        self._request_json("/api/tags", timeout=self.connect_timeout)
        return True

    def model_available(self):
        return self.model in self.list_models()

    def generate(self, system_prompt, user_prompt):
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": self.options,
        }
        data = self._request_json("/api/chat", payload=payload, method="POST")
        content = (data.get("message") or {}).get("content") or data.get("response") or ""
        if not content.strip():
            raise OllamaError("Ollama returned empty content")
        stats = {
            key: data.get(key)
            for key in (
                "prompt_eval_count",
                "eval_count",
                "total_duration",
                "load_duration",
                "eval_duration",
            )
            if key in data
        }
        return {"content": content, "stats": stats}
