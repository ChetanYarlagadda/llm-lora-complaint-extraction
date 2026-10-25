"""In-process check of the FastAPI service with the trained LoRA adapter (FastAPI TestClient, CPU by default).

    python scripts/api_smoke.py          # writes reports/results/api_smoke.json

The two narratives below are written for this check; they are not NHTSA complaints.
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("EXTRACTLAB_DEVICE", "cpu")
os.environ.setdefault("EXTRACTLAB_BACKEND", "lora")

import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

torch.set_num_threads(2)

NARRATIVES = [
    "While driving about 40 mph the brake pedal went to the floor and the car did not slow down. I rear-ended the "
    "vehicle in front of me. My passenger was taken to the hospital with a neck injury.",
    "The rearview camera screen goes black when I shift into reverse. It has happened several times this month and the "
    "dealer could not find the problem.",
]

if __name__ == "__main__":
    client = TestClient(app)
    out = {"device": os.environ["EXTRACTLAB_DEVICE"], "health": client.get("/health").json(), "requests": []}
    for text in NARRATIVES:
        t0 = time.perf_counter()
        r = client.post("/extract", json={"narrative": text})
        out["requests"].append({"narrative": text, "status": r.status_code, "response": r.json(),
                                "wall_s": round(time.perf_counter() - t0, 2)})
    bad = client.post("/extract", json={"narrative": ""})
    out["empty_narrative_status"] = bad.status_code
    path = ROOT / "reports" / "results" / "api_smoke.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
