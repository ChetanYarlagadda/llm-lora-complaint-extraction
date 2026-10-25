"""Local Ollama chat models with JSON-schema structured output, and an SQLite cache of every reply.

Decoding is greedy (temperature 0, fixed seed). For ``qwen3:4b`` thinking is switched off (``think: false``); the
local tag is a thinking build whose template opens a reasoning block, and with a JSON-schema ``format`` the
constrained decoder writes the JSON object directly. The latency stored with each reply is the wall time of the
original call, so cached re-runs still report real latencies.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests


@dataclass
class Reply:
    text: str
    latency_s: float
    cached: bool
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class OllamaJSON:
    """``/api/chat`` with ``format`` = JSON schema; replies cached under sha256 of the full request body."""

    def __init__(self, model: str, cache_path: Path, host: str = "http://localhost:11434", num_ctx: int = 4096,
                 num_predict: int = 128, timeout: int = 300) -> None:
        self.model, self.host, self.timeout = model, host, timeout
        self.options = {"temperature": 0.0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path))
        self.db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, model TEXT, request TEXT, reply TEXT, "
                        "latency_s REAL, prompt_tokens INTEGER, output_tokens INTEGER, created_utc TEXT)")
        self.hits = self.misses = 0
        self.new_seconds = 0.0

    def body(self, messages: list[dict], schema: dict) -> dict:
        """The request body (also the cache key)."""
        body = {"model": self.model, "messages": messages, "format": schema, "stream": False, "keep_alive": "5m",
                "options": self.options}
        if self.model.startswith("qwen3"):
            body["think"] = False
        return body

    def chat(self, messages: list[dict], schema: dict) -> Reply:
        body = self.body(messages, schema)
        request = json.dumps(body, sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()
        row = self.db.execute("SELECT reply, latency_s, prompt_tokens, output_tokens FROM replies WHERE key = ?", (key,)).fetchone()
        if row is not None:
            self.hits += 1
            return Reply(row[0], float(row[1]), True, row[2], row[3])
        t0 = time.perf_counter()
        r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        out = r.json()
        latency = time.perf_counter() - t0
        if "error" in out:
            raise RuntimeError(out["error"])
        text = out["message"]["content"]
        self.db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (key, self.model, request, text, latency, out.get("prompt_eval_count"), out.get("eval_count"),
                         datetime.now(timezone.utc).isoformat(timespec="seconds")))
        self.db.commit()
        self.misses += 1
        self.new_seconds += latency
        return Reply(text, latency, False, out.get("prompt_eval_count"), out.get("eval_count"))

    def total_seconds(self) -> tuple[int, float]:
        """Number of stored replies for this model and their summed model seconds (all runs)."""
        n, s = self.db.execute("SELECT count(*), coalesce(sum(latency_s), 0) FROM replies WHERE model = ?",
                               (self.model,)).fetchone()
        return int(n), float(s)

    def unload(self) -> None:
        """Ask Ollama to release the model's GPU memory now (used before HF training)."""
        try:
            requests.post(f"{self.host}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=60)
        except requests.RequestException:
            pass
