"""Flat-file parsing, cleaning, de-duplication, stratified sampling and prompt construction on synthetic data."""

import pandas as pd

from extractlab.data import CMPL_COLUMNS, clean_narrative, dedup_complaints, load_complaints, stratified_sample, to_records
from extractlab.prompts import prompted_messages, select_few_shot, target_json
from extractlab.schema import parse_output


def _row(odino, comp, narrative, crash="N", fire="N", injured="0", deaths="0", date="20250105", prod="V"):
    r = dict.fromkeys(CMPL_COLUMNS, "")
    r.update(ODINO=str(odino), MAKETXT="TOYOTA", CRASH=crash, FIRE=fire, INJURED=injured, DEATHS=deaths, COMPDESC=comp,
             LDATE=date, CDESCR=narrative, PROD_TYPE=prod)
    return "\t".join(r[c] for c in CMPL_COLUMNS)


def test_load_complaints_aggregates_rows(tmp_path):
    lines = [
        _row(1, "SERVICE BRAKES, HYDRAULIC:FOUNDATION", "Brakes failed and I hit a pole. INFORMATION REDACTED PURSUANT TO "
             "THE FREEDOM OF INFORMATION ACT (FOIA), 5 U.S.C. 552(B)(6)", crash="Y", injured="2"),
        _row(1, "ELECTRICAL SYSTEM", "Brakes failed and I hit a pole. INFORMATION REDACTED PURSUANT TO THE FREEDOM OF "
             "INFORMATION ACT (FOIA), 5 U.S.C. 552(B)(6)", crash="Y", injured="2"),
        _row(1, "TIRES", "child seat row", prod="T"),  # non-vehicle row of the same complaint is ignored
        _row(2, "ENGINE AND ENGINE COOLING:ENGINE", "Engine   caught    fire.", fire="Y", date="20250301"),
    ]
    path = tmp_path / "cmpl.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    df = load_complaints(path).set_index("odino")
    assert df.at[1, "components"] == ["ELECTRICAL SYSTEM", "SERVICE BRAKES"]
    assert bool(df.at[1, "crash"]) and df.at[1, "injured"] == 2 and not bool(df.at[1, "fire"])
    assert df.at[1, "narrative"] == "Brakes failed and I hit a pole."
    assert df.at[2, "components"] == ["ENGINE"] and bool(df.at[2, "fire"])
    assert df.at[2, "narrative"] == "Engine caught fire."
    assert clean_narrative(None) == ""


def _frame(n=200):
    rows = []
    for i in range(n):
        rows.append({"odino": 1000 + i, "received": pd.Timestamp("2025-01-01") + pd.Timedelta(days=i % 300),
                     "narrative": f"Complaint number {i} about the brakes and the steering of the car.",
                     "components": ["SERVICE BRAKES"] if i % 2 else ["STEERING", "SUSPENSION"],
                     "crash": i % 7 == 0, "fire": i % 11 == 0, "injured": int(i % 13 == 0), "deaths": int(i % 50 == 0)})
    return pd.DataFrame(rows)


def test_stratified_sample_quotas_and_determinism():
    df = _frame()
    a = stratified_sample(df, {"deaths": 2, "fire": 5, "crash": 5}, n_random=20, seed=3)
    b = stratified_sample(df.sample(frac=1, random_state=0), {"deaths": 2, "fire": 5, "crash": 5}, n_random=20, seed=3)
    assert list(a["odino"]) == list(b["odino"])  # independent of row order
    assert a["odino"].is_unique and len(a) == 32
    assert (a[a.stratum == "deaths"]["deaths"] > 0).all() and (a[a.stratum == "fire"]["fire"]).all()


def test_dedup_keeps_earliest_copy():
    df = _frame(10)
    dup = df.iloc[[3]].assign(odino=9999, received=pd.Timestamp("2026-05-01"))
    out = dedup_complaints(pd.concat([df, dup]))
    assert 9999 not in set(out["odino"]) and len(out) == 10


def test_few_shot_and_prompts():
    df = _frame()
    shots = select_few_shot(df, min_chars=10, max_chars=500)
    assert len(shots) == 4 and shots["odino"].is_unique
    first = shots.iloc[0]
    assert first["crash"] and first["injured"] > 0
    msgs = prompted_messages("My car stalled.", shots)
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 4 + ["user"]
    assert "UNKNOWN OR OTHER" in msgs[0]["content"] and msgs[-1]["content"].endswith("My car stalled.")
    for r, gold in zip(shots.itertuples(), to_records(shots)):
        assert parse_output(target_json(r))[0] == gold
