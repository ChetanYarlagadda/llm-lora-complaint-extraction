"""Reference labels for the 100 test narratives (``data/reference/reference_labels.csv``).

These are a reference spot-check made by a single annotator from the narrative text alone, before any model
output or NHTSA field of these complaints was looked at. They were not independently validated. Criteria:

* ``crash``: the narrative says the complainant's vehicle hit, or was hit by, another vehicle, object, animal or
  person in the incident described. Near misses and "could cause a crash" are not crashes.
* ``fire``: the narrative reports flames or the vehicle (or a part of it) burning. Smoke or a burning smell
  alone is not a fire.
* ``injured``: the number of people described as physically hurt (pain, wounds, fractures, treatment) who
  survived; one per person mentioned when no count is given. Emotional distress alone is not an injury.
* ``deaths``: the number of people the narrative says died.
* ``components``: up to three families (the 20 in ``schema.FAMILIES``, with their glosses) of the parts the
  narrative describes as failing or malfunctioning, not parts that were only damaged as a consequence. When no
  part can be identified the family is UNKNOWN OR OTHER.

``uncertain`` lists the fields whose call was a judgement (e.g. "glass got into our eyes" for ``injured``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from extractlab.schema import FAMILY_NAMES, canonical_components


def load_reference(path: Path) -> pd.DataFrame:
    """Reference labels indexed by complaint id, with components as lists."""
    df = pd.read_csv(path, dtype={"uncertain": str, "note": str}, keep_default_na=False)
    df["components"] = df["components"].map(lambda s: canonical_components([x.strip() for x in s.split(";") if x.strip()]))
    bad = [c for comps in df["components"] for c in comps if c not in FAMILY_NAMES]
    if bad:
        raise ValueError(f"unknown component families in reference labels: {bad}")
    for col in ("crash", "fire"):
        df[col] = df[col].astype(int).astype(bool)
    for col in ("injured", "deaths"):
        df[col] = df[col].astype(int)
    df["uncertain"] = df["uncertain"].map(lambda s: [x for x in s.split(";") if x])
    return df.set_index("odino")


def reference_records(ref: pd.DataFrame, ids: list[int]) -> list[dict]:
    """Records in the order of ``ids`` (every id must have a reference label)."""
    missing = [i for i in ids if i not in ref.index]
    if missing:
        raise KeyError(f"{len(missing)} test complaints have no reference label, e.g. {missing[:3]}")
    return [{"components": list(ref.at[i, "components"]), "crash": bool(ref.at[i, "crash"]), "fire": bool(ref.at[i, "fire"]),
             "injured": int(ref.at[i, "injured"]), "deaths": int(ref.at[i, "deaths"])} for i in ids]
