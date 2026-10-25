"""Prompts: a long instruction prompt for prompted models and a short one for the fine-tuned model.

Prompted models (Ollama qwen3:4b and llama3.2:3b, base Qwen2.5-0.5B) need the field definitions and the component
vocabulary in the prompt. The LoRA model learns both from its training targets, so its prompt is one sentence.
"""

from __future__ import annotations

import pandas as pd

from extractlab.data import hash_order
from extractlab.schema import FAMILIES, ComplaintRecord


def _family_lines() -> str:
    return "\n".join(f"  - {name}: {gloss}" for name, gloss in FAMILIES.items())


SYSTEM_PROMPT = f"""You read vehicle safety complaints filed with the U.S. National Highway Traffic Safety Administration (NHTSA) and fill in the structured fields of the complaint form.

Return one JSON object with exactly these fields:
- components: the vehicle component families involved in the problem (1 to 3 names), chosen from this list:
{_family_lines()}
- crash: true if the vehicle was involved in a crash or collision in the incident described, otherwise false.
- fire: true if the vehicle caught fire, otherwise false.
- injured: the number of people injured in the incident (0 if no injury is described).
- deaths: the number of people killed in the incident (0 if no death is described).

Use only the narrative. Reply with the JSON object only."""

LORA_SYSTEM = "Extract the NHTSA complaint form fields (components, crash, fire, injured, deaths) from the narrative as JSON."


def user_message(narrative: str) -> str:
    """The user turn for one complaint narrative."""
    return f"Complaint narrative:\n{narrative}"


def select_few_shot(train: pd.DataFrame, seed: int = 5, min_chars: int = 150, max_chars: int = 450) -> pd.DataFrame:
    """Four short training complaints that cover a crash with an injury, a fire, a multi-component problem and a
    plain single-component problem (taken in hash order, so the choice is deterministic)."""
    pool = train[train["narrative"].str.len().between(min_chars, max_chars)]
    pool = pool.assign(_h=hash_order(pool["odino"], seed)).sort_values("_h")
    rules = [
        lambda r: r.crash and r.injured > 0 and not r.fire,
        lambda r: r.fire and not r.crash,
        lambda r: len(r.components) >= 2 and not r.crash and not r.fire,
        lambda r: len(r.components) == 1 and not r.crash and not r.fire and r.injured == 0,
    ]
    picked = []
    for rule in rules:
        for r in pool.itertuples():
            if r.odino not in picked and rule(r):
                picked.append(r.odino)
                break
    return pool.set_index("odino").loc[picked].reset_index().drop(columns="_h")


def target_json(row) -> str:
    """Canonical JSON of a row's NHTSA fields."""
    return ComplaintRecord(components=list(row.components), crash=bool(row.crash), fire=bool(row.fire),
                           injured=int(row.injured), deaths=int(row.deaths)).to_json()


def prompted_messages(narrative: str, shots: pd.DataFrame | None = None) -> list[dict]:
    """Chat messages for a prompted model: system prompt, optional worked examples, then the complaint."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if shots is not None:
        for r in shots.itertuples():
            messages.append({"role": "user", "content": user_message(r.narrative)})
            messages.append({"role": "assistant", "content": target_json(r)})
    messages.append({"role": "user", "content": user_message(narrative)})
    return messages


def lora_messages(narrative: str) -> list[dict]:
    """Chat messages for the fine-tuned model (short instruction, no examples)."""
    return [{"role": "system", "content": LORA_SYSTEM}, {"role": "user", "content": user_message(narrative)}]
