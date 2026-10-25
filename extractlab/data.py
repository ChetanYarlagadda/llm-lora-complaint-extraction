"""NHTSA complaint flat file: download, parse into one row per complaint, and split into train / val / test.

Source: ``COMPLAINTS_RECEIVED_2025-2026.zip`` from https://static.nhtsa.gov/odi/ffdd/cmpl/ (one row per complaint,
product and component; tab-separated, no header). Only vehicle rows (``PROD_TYPE = 'V'``) are used. The narrative
(``CDESCR``) is the model input; the filer's structured answers (components, crash, fire, injured, deaths) are the
free supervision. City, VIN, dealer and operator fields are never read.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import requests

from extractlab.schema import canonical_components, component_family

BASE_URL = "https://static.nhtsa.gov/odi/ffdd"
COMPLAINTS_FILE = "cmpl/COMPLAINTS_RECEIVED_2025-2026.zip"

CMPL_COLUMNS = [
    "CMPLID", "ODINO", "MFR_NAME", "MAKETXT", "MODELTXT", "YEARTXT", "CRASH", "FAILDATE", "FIRE", "INJURED", "DEATHS",
    "COMPDESC", "CITY", "STATE", "VIN", "DATEA", "LDATE", "MILES", "OCCURENCES", "CDESCR", "CMPL_TYPE",
    "POLICE_RPT_YN", "PURCH_DT", "ORIG_OWNER_YN", "ANTI_BRAKES_YN", "CRUISE_CONT_YN", "NUM_CYLS", "DRIVE_TRAIN",
    "FUEL_SYS", "FUEL_TYPE", "TRANS_TYPE", "VEH_SPEED", "DOT", "TIRE_SIZE", "LOC_OF_TIRE", "TIRE_FAIL_TYPE",
    "ORIG_EQUIP_YN", "MANUF_DT", "SEAT_TYPE", "RESTRAINT_TYPE", "DEALER_NAME", "DEALER_TEL", "DEALER_CITY",
    "DEALER_STATE", "DEALER_ZIP", "PROD_TYPE", "REPAIRED_YN", "MEDICAL_ATTN", "VEHICLES_TOWED_YN",
    "STATE_OF_INCIDENT", "VEHICLE_OPERATOR",
]

# Temporal split by the date NHTSA received the complaint.
SPLITS = {
    "train": ("2025-01-01", "2025-12-31"),
    "val": ("2026-01-01", "2026-03-31"),
    "test": ("2026-04-01", "2026-09-30"),
}

_FOIA = re.compile(r"\*?\s*INFORMATION REDACTED PURSUANT TO THE FREEDOM OF INFORMATION ACT \(FOIA\),?\s*(5 U\.?S\.?C\.?\s*552\(B\)\(6\))?\.?",
                   re.I)
_WS = re.compile(r"\s+")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(raw_dir: Path, relative: str = COMPLAINTS_FILE, timeout: int = 600) -> Path:
    """Download the NHTSA zip into ``raw_dir`` (skipped when present) and extract its .txt file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / Path(relative).name
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        with requests.get(f"{BASE_URL}/{relative}", stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.replace(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        (name,) = [n for n in z.namelist() if n.lower().endswith(".txt")]
        txt = raw_dir / name
        if not txt.exists() or txt.stat().st_size != z.getinfo(name).file_size:
            z.extract(name, raw_dir)
    return txt


def manifest(raw_dir: Path, relative: str = COMPLAINTS_FILE) -> dict:
    """Size, sha256 and inner-file timestamp of the downloaded zip."""
    zp = raw_dir / Path(relative).name
    with zipfile.ZipFile(zp) as z:
        info = z.infolist()[0]
    return {"file": zp.name, "url": f"{BASE_URL}/{relative}", "bytes": zp.stat().st_size, "sha256": sha256(zp),
            "inner_file": info.filename, "inner_timestamp": "%04d-%02d-%02d %02d:%02d" % info.date_time[:5]}


def clean_narrative(text: str | None) -> str:
    """Strip NHTSA's FOIA redaction boilerplate and collapse whitespace (the ``[XXX]`` redactions stay)."""
    if not text:
        return ""
    return _WS.sub(" ", _FOIA.sub(" ", text)).strip()


def normalise_for_dedup(text: str) -> str:
    """Lower-case letters and digits only, for exact-duplicate detection."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def load_complaints(txt: Path) -> pd.DataFrame:
    """One row per vehicle complaint: id, received date, cleaned narrative and the structured fields."""
    con = duckdb.connect()
    con.execute("SET threads TO 2")
    cols = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in CMPL_COLUMNS) + "}"
    df = con.execute(
        f"""
        SELECT ODINO AS odino,
               min(strptime(LDATE, '%Y%m%d'))::DATE AS received,
               any_value(upper(trim(MAKETXT))) AS make,
               any_value(CDESCR) AS narrative_raw,
               bool_or(CRASH = 'Y') AS crash,
               bool_or(FIRE = 'Y') AS fire,
               coalesce(max(TRY_CAST(INJURED AS INTEGER)), 0) AS injured,
               coalesce(max(TRY_CAST(DEATHS AS INTEGER)), 0) AS deaths,
               list(DISTINCT COMPDESC) AS nhtsa_components
        FROM read_csv('{txt.as_posix()}', delim='\t', header=false, quote='', escape='', columns={cols},
                      strict_mode=false, encoding='utf-8')
        WHERE PROD_TYPE = 'V'
        GROUP BY ODINO
        """
    ).df()
    con.close()
    df["odino"] = df["odino"].astype("int64")
    df["received"] = pd.to_datetime(df["received"])
    df["narrative"] = df.pop("narrative_raw").map(clean_narrative)
    df["nhtsa_components"] = df["nhtsa_components"].map(lambda xs: sorted(x for x in xs if x))
    df["components"] = df["nhtsa_components"].map(lambda xs: canonical_components([component_family(x) for x in xs]))
    df["injured"] = df["injured"].clip(0, 99).astype(int)
    df["deaths"] = df["deaths"].clip(0, 99).astype(int)
    df["crash"] = df["crash"].astype(bool)
    df["fire"] = df["fire"].astype(bool)
    return df.sort_values("odino").reset_index(drop=True)


def hash_order(ids: pd.Series, seed: int) -> pd.Series:
    """A stable pseudo-random rank of each id (unchanged when other rows are added to the file)."""
    return ids.map(lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())


def stratified_sample(pool: pd.DataFrame, quotas: dict[str, int], n_random: int, seed: int) -> pd.DataFrame:
    """Draw ``quotas`` items for each rare stratum (in the given order), then ``n_random`` items from the rest.

    Strata: ``deaths``, ``fire``, ``injured``, ``crash`` (positive values). Items are taken in hash order, so the
    sample is deterministic. The ``stratum`` column records why each item was drawn.
    """
    pool = pool.assign(_h=hash_order(pool["odino"], seed)).sort_values("_h")
    chosen: list[pd.DataFrame] = []
    taken: set[int] = set()
    for field, n in quotas.items():
        cand = pool[(pool[field].astype(int) > 0) & ~pool["odino"].isin(taken)].head(n)
        chosen.append(cand.assign(stratum=field))
        taken |= set(cand["odino"])
    rest = pool[~pool["odino"].isin(taken)].head(n_random)
    chosen.append(rest.assign(stratum="random"))
    return pd.concat(chosen).drop(columns="_h").reset_index(drop=True)


def dedup_complaints(df: pd.DataFrame, min_chars: int = 30) -> pd.DataFrame:
    """Drop narratives shorter than ``min_chars`` and keep only the earliest complaint of each exact-duplicate
    narrative (so a later split never repeats an earlier narrative)."""
    df = df[df["narrative"].str.len() >= min_chars].copy()
    df["_norm"] = df["narrative"].map(normalise_for_dedup)
    return df.sort_values(["received", "odino"]).drop_duplicates("_norm", keep="first").drop(columns="_norm")


def split_pool(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """All complaints received in the split's date range."""
    lo, hi = SPLITS[split]
    return df[(df["received"] >= lo) & (df["received"] <= hi)]


def make_splits(df: pd.DataFrame, sizes: dict[str, dict], min_chars: int = 30) -> dict[str, pd.DataFrame]:
    """Temporal train / val / test samples drawn from the de-duplicated complaints.

    ``sizes[split] = {"quotas": {...}, "n_random": int, "seed": int}``.
    """
    df = dedup_complaints(df, min_chars)
    return {split: stratified_sample(split_pool(df, split), cfg["quotas"], cfg["n_random"], cfg["seed"])
            for split, cfg in sizes.items()}


def population_stats(df: pd.DataFrame) -> dict:
    """Field prevalence over every vehicle complaint in the file (the unsampled population)."""
    return {
        "complaints": int(len(df)),
        "received_from": str(df["received"].min().date()),
        "received_to": str(df["received"].max().date()),
        "crash": float(df["crash"].mean()),
        "fire": float(df["fire"].mean()),
        "injured_any": float((df["injured"] > 0).mean()),
        "deaths_any": float((df["deaths"] > 0).mean()),
        "components_per_complaint": float(df["components"].map(len).mean()),
        "narrative_chars_median": float(df["narrative"].str.len().median()),
    }


def to_records(df: pd.DataFrame) -> list[dict]:
    """The structured fields of each row as extraction records."""
    return [{"components": list(r.components), "crash": bool(r.crash), "fire": bool(r.fire),
             "injured": int(r.injured), "deaths": int(r.deaths)} for r in df.itertuples()]


def save_split(df: pd.DataFrame, path: Path) -> None:
    """Write a split to parquet (lists as JSON strings so any reader can load it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in ("components", "nhtsa_components"):
        out[col] = out[col].map(json.dumps)
    out.to_parquet(path, index=False)


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for col in ("components", "nhtsa_components"):
        df[col] = df[col].map(json.loads)
    return df
