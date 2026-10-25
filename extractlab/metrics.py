"""Field-level scores, exact match, bootstrap confidence intervals, paired tests and the noise-vs-error split.

Scoring is per item and pooled: every item contributes true-positive, false-positive and false-negative counts for
each field (components as (item, family) pairs; crash, fire, any injury and any death as binary decisions), so a
bootstrap resample of items simply re-sums the per-item counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from extractlab.schema import FAMILY_NAMES

F1_FIELDS = ["components", "crash", "fire", "injured", "deaths"]
# Per-item statistic columns.
STAT_COLS = ([f"{f}_{k}" for f in F1_FIELDS for k in ("tp", "fp", "fn")]
             + ["injured_count_ok", "deaths_count_ok", "exact", "valid"])


def _binary(gold: bool, pred: bool) -> tuple[int, int, int]:
    return int(gold and pred), int(pred and not gold), int(gold and not pred)


def item_stats(gold: dict, pred: dict | None) -> list[int]:
    """Counts for one item. An invalid prediction (None) is scored as the empty record."""
    valid = pred is not None
    p = pred or {"components": [], "crash": False, "fire": False, "injured": 0, "deaths": 0}
    g_set, p_set = set(gold["components"]), set(p["components"])
    row = [len(g_set & p_set), len(p_set - g_set), len(g_set - p_set)]
    row += _binary(bool(gold["crash"]), bool(p["crash"]))
    row += _binary(bool(gold["fire"]), bool(p["fire"]))
    row += _binary(gold["injured"] > 0, p["injured"] > 0)
    row += _binary(gold["deaths"] > 0, p["deaths"] > 0)
    exact = (g_set == p_set and bool(gold["crash"]) == bool(p["crash"]) and bool(gold["fire"]) == bool(p["fire"])
             and gold["injured"] == p["injured"] and gold["deaths"] == p["deaths"])
    row += [int(gold["injured"] == p["injured"]), int(gold["deaths"] == p["deaths"]), int(exact and valid), int(valid)]
    return row


def stats_matrix(golds: list[dict], preds: list[dict | None]) -> np.ndarray:
    """(n_items, len(STAT_COLS)) integer matrix."""
    return np.array([item_stats(g, p) for g, p in zip(golds, preds)], dtype=np.int64)


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return p, r, f


def scores_from_sums(s: np.ndarray, n: int) -> dict[str, float]:
    """Metrics from column sums of the stats matrix over ``n`` items."""
    col = dict(zip(STAT_COLS, s))
    out: dict[str, float] = {}
    f1s = []
    for f in F1_FIELDS:
        p, r, f1 = _prf(col[f"{f}_tp"], col[f"{f}_fp"], col[f"{f}_fn"])
        out[f"{f}_precision"], out[f"{f}_recall"], out[f"{f}_f1"] = p, r, f1
        f1s.append(f1)
    out["macro_field_f1"] = float(np.nanmean(f1s))
    out["injured_count_acc"] = col["injured_count_ok"] / n
    out["deaths_count_acc"] = col["deaths_count_ok"] / n
    out["exact_match"] = col["exact"] / n
    out["valid_rate"] = col["valid"] / n
    return out


def score(golds: list[dict], preds: list[dict | None]) -> dict[str, float]:
    """All metrics for one system on one set of items."""
    m = stats_matrix(golds, preds)
    return scores_from_sums(m.sum(axis=0), len(m))


def bootstrap_draws(n: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """(n_boot, n) matrix of how often each item is drawn in each resample (shared across systems = paired)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(row, minlength=n) for row in idx])


def bootstrap_scores(m: np.ndarray, draws: np.ndarray) -> pd.DataFrame:
    """Metrics of every bootstrap resample (rows) for one system's stats matrix."""
    sums = draws @ m
    n = m.shape[0]
    return pd.DataFrame([scores_from_sums(s, n) for s in sums])


def ci(values: pd.Series | np.ndarray, level: float = 0.95) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


def paired_p(diff: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a paired difference (share of resamples on the other side of 0, doubled)."""
    d = np.asarray(diff, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def per_family_f1(golds: list[dict], preds: list[dict | None]) -> pd.DataFrame:
    """Support, precision, recall and F1 for each component family."""
    rows = []
    for fam in FAMILY_NAMES:
        g = np.array([fam in x["components"] for x in golds])
        p = np.array([bool(y) and fam in y["components"] for y in preds])
        tp, fp, fn = int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum())
        pr, rc, f1 = _prf(tp, fp, fn)
        rows.append({"family": fam, "support": int(g.sum()), "predicted": int(p.sum()), "precision": pr, "recall": rc, "f1": f1})
    return pd.DataFrame(rows)


def decisions(rec: dict | None) -> dict[str, bool]:
    """A record as binary decisions: one per component family plus crash, fire, any injury, any death."""
    r = rec or {"components": [], "crash": False, "fire": False, "injured": 0, "deaths": 0}
    d = {f"component:{f}": f in r["components"] for f in FAMILY_NAMES}
    d.update({"crash": bool(r["crash"]), "fire": bool(r["fire"]), "injured": r["injured"] > 0, "deaths": r["deaths"] > 0})
    return d


def field_of(decision: str) -> str:
    return "components" if decision.startswith("component:") else decision


def noise_vs_error(nhtsa: list[dict], reference: list[dict], preds: list[dict | None]) -> pd.DataFrame:
    """Every decision where a model disagrees with the NHTSA field, split by the reference label.

    ``label noise``: the model agrees with the reference label (the narrative), so the NHTSA field is what is off.
    ``model error``: the NHTSA field and the reference label agree and the model does not.
    Decisions are binary, so every disagreement falls in exactly one of the two groups.
    """
    rows = []
    for i, (n, r, p) in enumerate(zip(nhtsa, reference, preds)):
        dn, dr, dp = decisions(n), decisions(r), decisions(p)
        for k in dn:
            if dp[k] != dn[k]:
                rows.append({"item": i, "decision": k, "field": field_of(k), "nhtsa": dn[k], "reference": dr[k],
                             "model": dp[k], "kind": "label noise" if dp[k] == dr[k] else "model error",
                             "direction": "model says yes" if dp[k] else "model says no"})
    return pd.DataFrame(rows, columns=["item", "decision", "field", "nhtsa", "reference", "model", "kind", "direction"])
