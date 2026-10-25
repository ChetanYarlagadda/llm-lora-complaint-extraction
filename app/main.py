"""FastAPI service: complaint narrative in, validated JSON record out.

    uvicorn app.main:app --port 8000          # Swagger UI at http://localhost:8000/docs

Backends (``EXTRACTLAB_BACKEND``):

* ``lora`` (default when a trained adapter exists): Qwen2.5-0.5B-Instruct + the LoRA adapter from the last pipeline
  run (``data/cache/lora/<key>``, or ``EXTRACTLAB_ADAPTER``), greedy constrained decoding, so every reply is a
  valid record. Runs on the GPU when one is available (``EXTRACTLAB_DEVICE=cpu`` forces the CPU).
* ``keyword``: the rule baseline, no model download (used by the tests).
"""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from extractlab.classifiers import keyword_record
from extractlab.schema import FAMILIES, ComplaintRecord, json_schema, parse_output

ROOT = Path(__file__).resolve().parents[1]


class ExtractRequest(BaseModel):
    narrative: str = Field(min_length=1, max_length=4000, description="Complaint narrative as filed with NHTSA")


class ExtractResponse(BaseModel):
    record: ComplaintRecord
    backend: str
    latency_ms: float


class Extractor(Protocol):
    name: str

    def __call__(self, narrative: str) -> str: ...


class KeywordExtractor:
    name = "keyword"

    def __call__(self, narrative: str) -> str:
        return json.dumps(keyword_record(narrative))


class LoraExtractor:
    """Base model + merged LoRA adapter with constrained greedy decoding."""

    name = "lora"

    def __init__(self, adapter_dir: Path) -> None:
        from extractlab import lora

        self._lora = lora
        self.tok, base = lora.load_base()
        self.model = lora.load_adapter(base, adapter_dir)

    def __call__(self, narrative: str) -> str:
        from extractlab.prompts import lora_messages

        return self._lora.generate(self.model, self.tok, [lora_messages(narrative)], constrained=True)[0]


def default_adapter() -> Path | None:
    """Adapter directory from ``EXTRACTLAB_ADAPTER`` or from the last pipeline run's metadata."""
    if os.getenv("EXTRACTLAB_ADAPTER"):
        return Path(os.environ["EXTRACTLAB_ADAPTER"])
    meta = ROOT / "reports" / "results" / "run_metadata.json"
    if meta.exists():
        key = json.loads(meta.read_text()).get("info", {}).get("lora", {}).get("cache")
        path = ROOT / "data" / "cache" / "lora" / str(key)
        if key and (path / "adapter_config.json").exists():
            return path
    return None


@lru_cache(maxsize=1)
def get_extractor() -> Extractor:
    backend = os.getenv("EXTRACTLAB_BACKEND")
    adapter = default_adapter()
    if backend == "keyword" or (backend is None and adapter is None):
        return KeywordExtractor()
    if adapter is None:
        raise RuntimeError("no LoRA adapter found: run scripts/run_pipeline.py or set EXTRACTLAB_ADAPTER")
    return LoraExtractor(adapter)


app = FastAPI(title="NHTSA complaint extraction", version="1.0.0",
              description="Turns a vehicle complaint narrative into a validated JSON record "
                          "(components, crash, fire, injured, deaths).")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": get_extractor().name}


@app.get("/schema")
def schema() -> dict:
    """The JSON schema of the record and the component families with their descriptions."""
    return {"schema": json_schema(), "families": FAMILIES}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    ext = get_extractor()
    t0 = time.perf_counter()
    raw = ext(req.narrative)
    record, error = parse_output(raw)
    if record is None:
        raise HTTPException(status_code=502, detail={"error": error, "raw": raw[:500]})
    return ExtractResponse(record=ComplaintRecord(**record), backend=ext.name,
                           latency_ms=round(1000 * (time.perf_counter() - t0), 1))
