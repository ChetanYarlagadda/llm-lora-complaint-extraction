"""Reproduce every table and figure: data, reference spot-check, all extraction systems, scoring and error analysis.

    python scripts/run_pipeline.py            # full run (100 test complaints)
    python scripts/run_pipeline.py --quick    # smoke test: 6 test complaints, tiny training runs; outputs in data/cache/smoke/

Everything expensive is cached under data/cache/ with keys that include its settings and inputs: the parsed
complaints, the splits, the DistilBERT weights, the LoRA adapter, every generation of the Hugging Face models and
every Ollama reply (with its original latency). A re-run only computes what is missing.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from extractlab import classifiers as clf  # noqa: E402
from extractlab import lora  # noqa: E402
from extractlab import metrics as M  # noqa: E402
from extractlab.data import (dedup_complaints, download, load_complaints, load_split, make_splits, manifest,  # noqa: E402
                             population_stats, save_split, split_pool, to_records)
from extractlab.figures import make_all  # noqa: E402
from extractlab.llm import OllamaJSON  # noqa: E402
from extractlab.prompts import lora_messages, prompted_messages, select_few_shot, target_json  # noqa: E402
from extractlab.reference import load_reference, reference_records  # noqa: E402
from extractlab.schema import json_schema, parse_output  # noqa: E402
from extractlab.tracking import init_mlflow, log_system  # noqa: E402

torch.set_num_threads(2)

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
REFERENCE = ROOT / "data" / "reference" / "reference_labels.csv"

SIZES = {
    "train": {"quotas": {"deaths": 35, "fire": 125, "injured": 150, "crash": 150}, "n_random": 1040, "seed": 11},
    "val": {"quotas": {"deaths": 6, "fire": 40, "injured": 50, "crash": 50}, "n_random": 254, "seed": 12},
    "test": {"quotas": {"deaths": 8, "fire": 12, "injured": 15, "crash": 15}, "n_random": 50, "seed": 13},
}
N_LATENCY = 10  # items timed one by one (batch size 1) for the fine-tuned models and the classifiers
OLLAMA_MODELS = {"qwen3": "qwen3:4b", "llama32": "llama3.2:3b"}

# System id -> (display name, family of method). Order = table order.
SYSTEMS = {
    "keyword": ("Keyword rules", "rules"),
    "tfidf": ("TF-IDF + LR, 1.5k labels", "classifier"),
    "tfidf_full": ("TF-IDF + LR, all 2025 labels", "classifier"),
    "distilbert": ("DistilBERT, 1.5k labels", "classifier"),
    "qwen05_zs": ("Qwen2.5-0.5B zero-shot, constrained", "prompted"),
    "llama32_fs": ("llama3.2:3b few-shot", "prompted"),
    "qwen3_zs": ("qwen3:4b zero-shot", "prompted"),
    "qwen3_fs": ("qwen3:4b few-shot", "prompted"),
    "lora_free": ("Qwen2.5-0.5B + LoRA, free", "fine-tuned"),
    "lora": ("Qwen2.5-0.5B + LoRA, constrained", "fine-tuned"),
}
MAIN = "lora"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


class Compute:
    """Per stage: wall time in this run (0 when served from the cache), the time it took when it was computed, and
    whether it used the GPU."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, stage: str, device: str, seconds: float, cached: bool, note: str = "",
            computed_seconds: float | None = None) -> None:
        self.rows.append({"stage": stage, "device": device, "seconds_this_run": round(seconds, 2), "cached": cached,
                          "seconds_when_computed": round(seconds if computed_seconds is None else computed_seconds, 2),
                          "note": note})


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- data


def load_data(quick: bool) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict, dict]:
    txt = download(RAW)
    man = manifest(RAW)
    key = man["sha256"][:12]
    parsed = CACHE / f"complaints__{key}.parquet"
    if parsed.exists():
        df = load_split(parsed)
    else:
        df = load_complaints(txt)
        save_split(df, parsed)
    pop = population_stats(df)
    skey = lora.cache_key({"data": key, "sizes": SIZES})
    sdir = CACHE / f"splits__{skey}"
    if not (sdir / "test.parquet").exists():
        for name, part in make_splits(df, SIZES).items():
            save_split(part, sdir / f"{name}.parquet")
    splits = {name: load_split(sdir / f"{name}.parquet") for name in SIZES}
    full_train = split_pool(dedup_complaints(df), "train")
    if quick:
        splits = {"train": splits["train"].head(64), "val": splits["val"].head(40),
                  "test": splits["test"].sort_values("odino").head(6)}
    splits["test"] = splits["test"].sort_values("odino").reset_index(drop=True)
    return splits, full_train, pop, man


def data_summary(splits: dict[str, pd.DataFrame], full_train: pd.DataFrame, pop: dict) -> pd.DataFrame:
    rows = [{"set": "all vehicle complaints", "n": pop["complaints"], "crash": pop["crash"], "fire": pop["fire"],
             "injured_any": pop["injured_any"], "deaths_any": pop["deaths_any"],
             "components_per_complaint": pop["components_per_complaint"], "narrative_chars_median": pop["narrative_chars_median"],
             "received_from": pop["received_from"], "received_to": pop["received_to"]}]
    for name, part in [("train pool (2025, de-duplicated)", full_train)] + list(splits.items()):
        rows.append({"set": name, "n": len(part), "crash": part["crash"].mean(), "fire": part["fire"].mean(),
                     "injured_any": (part["injured"] > 0).mean(), "deaths_any": (part["deaths"] > 0).mean(),
                     "components_per_complaint": part["components"].map(len).mean(),
                     "narrative_chars_median": part["narrative"].str.len().median(),
                     "received_from": str(part["received"].min().date()), "received_to": str(part["received"].max().date())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- label quality


def label_quality(nhtsa: list[dict], ref: list[dict], uncertain: list[list[str]]) -> pd.DataFrame:
    """Agreement of the NHTSA fields with the reference labels, per field (reference = narrative = truth)."""
    rows = []
    for subset in ("all", "confident"):
        keep = [True] * len(nhtsa) if subset == "all" else None
        for field in M.F1_FIELDS:
            if subset == "confident":
                keep = [field not in u for u in uncertain]
            g = [r for r, k in zip(ref, keep) if k]
            p = [n for n, k in zip(nhtsa, keep) if k]
            s = M.score(g, p)
            dn = [M.decisions(x) for x in p]
            dr = [M.decisions(x) for x in g]
            keys = [k for k in dn[0] if M.field_of(k) == field] if dn else []
            n_yes_no = sum(a[k] and not b[k] for a, b in zip(dn, dr) for k in keys)
            n_no_yes = sum(b[k] and not a[k] for a, b in zip(dn, dr) for k in keys)
            items_agree = sum(all(a[k] == b[k] for k in keys) for a, b in zip(dn, dr))
            rows.append({"subset": subset, "field": field, "items": len(g), "items_agree": items_agree,
                         "item_agreement": items_agree / len(g) if g else float("nan"),
                         "nhtsa_yes_narrative_no": n_yes_no, "nhtsa_no_narrative_yes": n_no_yes,
                         "precision": s[f"{field}_precision"], "recall": s[f"{field}_recall"], "f1": s[f"{field}_f1"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- systems


def run_keyword(test: pd.DataFrame) -> tuple[list[str], list[float]]:
    out, lat = [], []
    for t in test["narrative"]:
        t0 = time.perf_counter()
        out.append(json.dumps(clf.keyword_record(t)))
        lat.append(time.perf_counter() - t0)
    return out, lat


def cached_system(name: str, payload: dict, comp: Compute, device: str, fn) -> tuple[list[str], list[float], dict]:
    """Replies, latencies and info of a classifier system, cached on disk under a hash of ``payload``."""
    path = CACHE / "predictions" / f"{name}__{lora.cache_key(payload)}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        info = saved["info"]
        before = saved.get("wall_seconds", info.get("fit_seconds", sum(h["train_s"] for h in info.get("history", []))))
        comp.add(name, device, 0.0, True, computed_seconds=before)
        return saved["replies"], saved["latency_s"], info
    t0 = time.perf_counter()
    replies, lat, info = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"replies": replies, "latency_s": lat, "info": info, "wall_seconds": time.perf_counter() - t0},
                               default=float))
    return replies, lat, info


def run_tfidf(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, comp: Compute, name: str) -> tuple[list[str], list[float], dict]:
    t0 = time.perf_counter()
    y_train, y_val = clf.label_matrix(train), clf.label_matrix(val)
    predict = clf.tfidf_lr(train["narrative"].tolist(), y_train)
    th = clf.tune_thresholds(predict(val["narrative"].tolist()), y_val)
    fit_s = time.perf_counter() - t0
    comp.add(name, "cpu", fit_s, False, f"fit on {len(train):,} complaints + threshold tuning")
    t1 = time.perf_counter()
    probs = predict(test["narrative"].tolist())
    per_item = (time.perf_counter() - t1) / len(test)
    recs = clf.records_from_probs(probs, th)
    lat = []
    for t in test["narrative"].head(N_LATENCY):
        t2 = time.perf_counter()
        clf.records_from_probs(predict([t]), th)
        lat.append(time.perf_counter() - t2)
    return [json.dumps(r) for r in recs], lat, {"thresholds": th.tolist(), "batch_seconds_per_item": per_item, "fit_seconds": fit_s}


def run_distilbert(train, val, test, comp: Compute, cfg: clf.BertSettings) -> tuple[list[str], list[float], dict]:
    key = lora.cache_key({"cfg": cfg.__dict__, "train": train["odino"].tolist(), "val": val["odino"].tolist()})
    out_dir = CACHE / "distilbert" / key
    y_train, y_val = clf.label_matrix(train), clf.label_matrix(val)

    def select(val_probs: np.ndarray) -> float:
        return M.score(to_records(val), clf.records_from_probs(val_probs, np.full(len(clf.LABELS), 0.5)))["macro_field_f1"]

    cached = (out_dir / "history.json").exists()
    t0 = time.perf_counter()
    clf.train_bert(cfg, train["narrative"].tolist(), y_train, val["narrative"].tolist(), y_val, out_dir, select, log)
    model, tok = clf.load_bert(out_dir)
    th = clf.tune_thresholds(clf.bert_predict(model, tok, val["narrative"].tolist(), cfg.max_length), y_val)
    probs = clf.bert_predict(model, tok, test["narrative"].tolist(), cfg.max_length)
    lat = []
    for t in test["narrative"].head(N_LATENCY):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        clf.records_from_probs(clf.bert_predict(model, tok, [t], cfg.max_length), th)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - t1)
    comp.add("distilbert", "gpu", time.perf_counter() - t0, cached,
             f"training ({cfg.epochs} epochs) + val/test inference" if not cached else "inference only")
    hist = json.loads((out_dir / "history.json").read_text())["history"]
    del model
    free_gpu()
    return [json.dumps(r) for r in clf.records_from_probs(probs, th)], lat, {"thresholds": th.tolist(), "history": hist, "cache": key}


def _gen_path(name: str, model_key: str, constrained: bool, prompts, ids) -> Path:
    """Cache file of one Hugging Face system's generations (decoder version 2: tie-stable constrained decoding)."""
    payload = {"model": model_key, "constrained": constrained, "prompts": prompts, "ids": ids, "max_new": 128}
    if constrained:
        payload["decoder"] = 2
    return CACHE / "generations" / f"{name}__{lora.cache_key(payload)}.json"


def hf_generations(name: str, model, tok, prompts: list[list[dict]], ids: list[int], constrained: bool, model_key: str,
                   comp: Compute, n_single: int = N_LATENCY) -> tuple[list[str], list[float], dict]:
    """Cached greedy generations for one Hugging Face system, plus batch-1 latencies on the first ``n_single`` items
    (with ``n_single = 0`` the latency is the batched wall time divided by the number of items) and, for constrained
    decoding, how often the constraint overrode the model's best token."""
    path = _gen_path(name, model_key, constrained, prompts, ids)
    if path.exists():
        saved = json.loads(path.read_text())
        before = saved.get("wall_seconds", saved["batch_seconds"] + (sum(saved["latency_s"]) if n_single else 0.0))
        comp.add(name, "gpu", 0.0, True, computed_seconds=before)
        return saved["replies"], saved["latency_s"], saved.get("constraint", {})
    t0 = time.perf_counter()
    stats: dict = {}
    replies = lora.generate(model, tok, prompts, constrained, stats=stats)
    batch_s = time.perf_counter() - t0
    if n_single:
        lat = lora.time_single(model, tok, prompts[:n_single], constrained)
    else:
        lat = [batch_s / len(prompts)] * len(prompts)
    comp.add(name, "gpu", time.perf_counter() - t0, False, f"batched generation {batch_s:.1f} s + {n_single} timed single requests")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"replies": replies, "latency_s": lat, "batch_seconds": batch_s, "constraint": stats,
                                "wall_seconds": time.perf_counter() - t0}))
    return replies, lat, stats


def run_qwen_hf(train: pd.DataFrame, test: pd.DataFrame, comp: Compute, quick: bool) -> tuple[dict, dict, dict]:
    """Base Qwen2.5-0.5B zero-shot (constrained), LoRA training, LoRA free and constrained."""
    replies, lat, info = {}, {}, {}
    ids = test["odino"].tolist()
    zs_prompts = [prompted_messages(t) for t in test["narrative"]]
    lora_prompts = [lora_messages(t) for t in test["narrative"]]

    cfg = lora.LoraSettings(max_steps=8 if quick else None)
    pairs = [(lora_messages(r.narrative), target_json(r)) for r in train.itertuples()]
    akey = lora.cache_key({"cfg": cfg.__dict__, "train": train["odino"].tolist(), "targets": [p[1] for p in pairs]})
    adapter_dir = CACHE / "lora" / akey

    tok = model = None
    if not _gen_path("qwen05_zs", lora.BASE_MODEL, True, zs_prompts, ids).exists():
        t0 = time.perf_counter()
        tok, model = lora.load_base()
        comp.add("load Qwen2.5-0.5B", "gpu", time.perf_counter() - t0, False)
    replies["qwen05_zs"], lat["qwen05_zs"], info["constraint_qwen05_zs"] = hf_generations(
        "qwen05_zs", model, tok, zs_prompts, ids, True, lora.BASE_MODEL, comp, n_single=0)
    del model
    free_gpu()

    t0 = time.perf_counter()
    res = lora.train_lora(cfg, pairs, adapter_dir, log)
    comp.add("lora training", "gpu", 0.0 if res.cached else time.perf_counter() - t0, res.cached,
             f"{len(pairs):,} examples, {res.tokens:,} tokens, {res.train_seconds:.0f} s in the training loop",
             computed_seconds=res.train_seconds if res.cached else None)
    info["lora"] = {"cache": akey, "train_seconds": res.train_seconds, "tokens": res.tokens, "trainable_params": res.trainable_params,
                    "examples": len(pairs), "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()}}
    pd.DataFrame(res.history).to_csv(CACHE / "lora_history_latest.csv", index=False)
    info["lora_history"] = res.history

    model_key = f"{lora.BASE_MODEL}+lora:{akey}"
    if not (_gen_path("lora_free", model_key, False, lora_prompts, ids).exists()
            and _gen_path("lora", model_key, True, lora_prompts, ids).exists()):
        t0 = time.perf_counter()
        tok, base = lora.load_base()
        model = lora.load_adapter(base, adapter_dir)
        comp.add("load Qwen2.5-0.5B + adapter", "gpu", time.perf_counter() - t0, False)
    else:
        tok = model = None
    for name, constrained in (("lora_free", False), ("lora", True)):
        replies[name], lat[name], stats = hf_generations(name, model, tok, lora_prompts, ids, constrained, model_key, comp)
        if constrained:
            info[f"constraint_{name}"] = stats
    del model
    free_gpu()
    return replies, lat, info


def run_ollama(train: pd.DataFrame, test: pd.DataFrame, comp: Compute) -> tuple[dict, dict, dict]:
    shots = select_few_shot(train)
    schema = json_schema()
    configs = {"qwen3_zs": ("qwen3", None), "qwen3_fs": ("qwen3", shots), "llama32_fs": ("llama32", shots)}
    replies, lat, usage = {}, {}, {}
    for name, (mkey, ex) in configs.items():
        client = OllamaJSON(OLLAMA_MODELS[mkey], CACHE / "ollama_cache.sqlite")
        client.chat([{"role": "user", "content": "Complaint narrative:\nWarm-up request."}], schema)  # loads the model
        t0 = time.perf_counter()
        out = [client.chat(prompted_messages(t, ex), schema) for t in test["narrative"]]
        wall = time.perf_counter() - t0
        replies[name] = [r.text for r in out]
        lat[name] = [r.latency_s for r in out]
        usage[name] = {"model": OLLAMA_MODELS[mkey], "new_calls": client.misses, "cached_calls": client.hits,
                       "new_model_seconds": round(client.new_seconds, 1),
                       "prompt_tokens_median": float(np.median([r.prompt_tokens or 0 for r in out])),
                       "output_tokens_median": float(np.median([r.output_tokens or 0 for r in out]))}
        comp.add(name, "gpu", wall if client.misses else 0.0, client.misses == 0, f"{client.misses} new Ollama calls",
                 computed_seconds=sum(lat[name]))
        if name != "qwen3_zs" and client.misses:  # free the GPU (qwen3 stays loaded between its two configs)
            client.unload()
    stored = OllamaJSON(OLLAMA_MODELS["qwen3"], CACHE / "ollama_cache.sqlite")
    usage["all_runs_model_seconds"] = {m: stored.db.execute("SELECT count(*), coalesce(sum(latency_s),0) FROM replies WHERE model = ?",
                                                            (m,)).fetchone() for m in OLLAMA_MODELS.values()}
    usage["few_shot_ids"] = shots["odino"].tolist()
    return replies, lat, usage


# --------------------------------------------------------------------------- scoring


def parse_all(replies: dict[str, list[str]]) -> tuple[dict[str, list], dict[str, list[str]]]:
    preds, errors = {}, {}
    for name, texts in replies.items():
        parsed = [parse_output(t) for t in texts]
        preds[name] = [p for p, _ in parsed]
        errors[name] = [e for _, e in parsed]
    return preds, errors


def score_tables(golds: dict[str, list[dict]], preds: dict[str, list], lat: dict[str, list[float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point estimates with bootstrap CIs (per label set) and paired comparisons against the main system."""
    rows, comps = [], []
    n = len(next(iter(golds.values())))
    draws = M.bootstrap_draws(n, 2000, seed=0)
    tested = ("macro_field_f1", "exact_match", "components_f1")
    for label_set, gold in golds.items():
        boots, points = {}, {}
        for name, pred in preds.items():
            mat = M.stats_matrix(gold, pred)
            points[name] = M.scores_from_sums(mat.sum(axis=0), n)
            boots[name] = M.bootstrap_scores(mat, draws)
            row = {"labels": label_set, "system": name, "display": SYSTEMS[name][0], "kind": SYSTEMS[name][1], "n": n}
            for k, v in points[name].items():
                row[k] = v
                row[f"{k}_lo"], row[f"{k}_hi"] = M.ci(boots[name][k])
            row["latency_median_s"] = float(np.median(lat[name]))
            row["latency_p95_s"] = float(np.quantile(lat[name], 0.95))
            rows.append(row)
        if MAIN not in preds:
            continue
        for metric in tested:  # Holm correction within each (label set, metric) family of comparisons
            block = []
            for name in preds:
                if name in (MAIN, "lora_free"):  # free decoding of the same model is reported separately
                    continue
                d = boots[MAIN][metric].to_numpy() - boots[name][metric].to_numpy()
                lo, hi = M.ci(d)
                block.append({"labels": label_set, "metric": metric, "system": MAIN, "baseline": name,
                              "diff": points[MAIN][metric] - points[name][metric], "diff_lo": lo, "diff_hi": hi,
                              "p_boot": M.paired_p(d)})
            for b, ph in zip(block, M.holm([b["p_boot"] for b in block])):
                b["p_holm"] = ph
            comps += block
    return pd.DataFrame(rows), pd.DataFrame(comps)


def disputed_labels(nhtsa: list[dict], reference: list[dict], preds: dict[str, list], ids: list[int],
                    ref: pd.DataFrame) -> pd.DataFrame:
    """Every decision where the NHTSA field and the reference label disagree, with how many systems side with each.

    The free-decoding LoRA run is left out (it is the same model as the constrained one).
    """
    systems = [s for s in preds if s != "lora_free"]
    rows = []
    for i, odino in enumerate(ids):
        dn, dr = M.decisions(nhtsa[i]), M.decisions(reference[i])
        for k in dn:
            if dn[k] == dr[k]:
                continue
            with_ref = [s for s in systems if M.decisions(preds[s][i])[k] == dr[k]]
            rows.append({"odino": odino, "decision": k, "field": M.field_of(k), "nhtsa": dn[k], "reference": dr[k],
                         "systems_with_reference": len(with_ref), "n_systems": len(systems),
                         "lora_with_reference": MAIN in with_ref, "systems_siding_with_reference": ";".join(with_ref),
                         "reference_uncertain": ";".join(ref.at[odino, "uncertain"]), "reference_note": ref.at[odino, "note"]})
    return pd.DataFrame(rows)


def latency_table(lat: dict[str, list[float]], extra: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, v in lat.items():
        rows.append({"system": name, "display": SYSTEMS[name][0], "n_timed": len(v), "median_s": float(np.median(v)),
                     "p95_s": float(np.quantile(v, 0.95)), "mean_s": float(np.mean(v)),
                     "how": extra.get(name, {}).get("how", "")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test on 6 test complaints")
    ap.add_argument("--no-full-tfidf", action="store_true", help="skip TF-IDF on the full 2025 pool")
    args = ap.parse_args()
    base = CACHE / "smoke" if args.quick else ROOT
    results, figures = base / "reports" / "results", base / "reports" / "figures"
    results.mkdir(parents=True, exist_ok=True)
    comp = Compute()
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    splits, full_train, pop, man = load_data(args.quick)
    comp.add("data", "cpu", time.perf_counter() - t0, False, "parse NHTSA file / load cached splits")
    train, val, test = splits["train"], splits["val"], splits["test"]
    ids = test["odino"].tolist()
    log(f"train {len(train):,}, val {len(val):,}, test {len(test):,}; full 2025 pool {len(full_train):,}")
    data_summary(splits, full_train, pop).to_csv(results / "data_summary.csv", index=False)

    ref = load_reference(REFERENCE)
    nhtsa = to_records(test)
    reference = reference_records(ref, ids)
    uncertain = [list(ref.at[i, "uncertain"]) for i in ids]
    label_quality(nhtsa, reference, uncertain).to_csv(results / "label_quality.csv", index=False)

    replies: dict[str, list[str]] = {}
    lat: dict[str, list[float]] = {}
    info: dict[str, dict] = {}

    t0 = time.perf_counter()
    replies["keyword"], lat["keyword"] = run_keyword(test)
    comp.add("keyword", "cpu", time.perf_counter() - t0, False)
    split_ids = {"val": val["odino"].tolist(), "test": ids, "v": 1}
    replies["tfidf"], lat["tfidf"], info["tfidf"] = cached_system(
        "tfidf", {**split_ids, "train": train["odino"].tolist()}, comp, "cpu", lambda: run_tfidf(train, val, test, comp, "tfidf"))
    if not args.no_full_tfidf:
        pool = full_train if not args.quick else full_train.head(2000)
        replies["tfidf_full"], lat["tfidf_full"], info["tfidf_full"] = cached_system(
            "tfidf_full", {**split_ids, "train": pool["odino"].tolist()}, comp, "cpu",
            lambda: run_tfidf(pool, val, test, comp, "tfidf_full"))
        info["tfidf_full"]["train_n"] = len(pool)

    bert_cfg = clf.BertSettings(epochs=1 if args.quick else 3)
    replies["distilbert"], lat["distilbert"], info["distilbert"] = cached_system(
        "distilbert", {**split_ids, "train": train["odino"].tolist(), "cfg": bert_cfg.__dict__}, comp, "gpu",
        lambda: run_distilbert(train, val, test, comp, bert_cfg))
    r, latency, hf_info = run_qwen_hf(train, test, comp, args.quick)
    replies.update(r)
    lat.update(latency)
    info.update(hf_info)
    r, latency, usage = run_ollama(train, test, comp)
    replies.update(r)
    lat.update(latency)
    info["ollama"] = usage

    order = [s for s in SYSTEMS if s in replies]
    replies = {s: replies[s] for s in order}
    lat = {s: lat[s] for s in order}
    preds, errors = parse_all(replies)

    # predictions (one row per system and complaint; no narrative text)
    rows = []
    for s in order:
        for i, odino in enumerate(ids):
            p = preds[s][i]
            rows.append({"system": s, "odino": odino, "valid": p is not None, "error": errors[s][i],
                         "prediction": json.dumps(p) if p else "", "raw_reply": replies[s][i][:400]})
    pd.DataFrame(rows).to_csv(results / "predictions.csv", index=False)

    golds = {"nhtsa": nhtsa, "reference": reference}
    scores, comparisons = score_tables(golds, preds, lat)
    scores.to_csv(results / "scores.csv", index=False)
    comparisons.to_csv(results / "comparisons.csv", index=False)

    fam_rows = []
    for label_set, gold in golds.items():
        for s in order:
            t = M.per_family_f1(gold, preds[s])
            t.insert(0, "system", s)
            t.insert(0, "labels", label_set)
            fam_rows.append(t)
    pd.concat(fam_rows).to_csv(results / "per_family.csv", index=False)

    nve = []
    for s in order:
        t = M.noise_vs_error(nhtsa, reference, preds[s])
        t.insert(0, "system", s)
        t["odino"] = [ids[i] for i in t["item"]]
        nve.append(t.drop(columns="item"))
    nve = pd.concat(nve, ignore_index=True)
    nve.to_csv(results / "noise_vs_error.csv", index=False)
    summary = (nve.groupby(["system", "field", "kind"]).size().unstack("kind", fill_value=0)
               .reindex(columns=["label noise", "model error"], fill_value=0).reset_index())
    summary.to_csv(results / "noise_vs_error_summary.csv", index=False)
    # every disagreement of the main system with an NHTSA field, with the reference note and how many systems agree
    n_dis = nve[nve.system != "lora_free"].groupby(["odino", "decision"])["system"].nunique()
    main_rows = nve[nve.system == MAIN].copy()
    main_rows["systems_disagreeing_with_nhtsa"] = [int(n_dis[(o, d)]) for o, d in zip(main_rows.odino, main_rows.decision)]
    main_rows["n_systems"] = len(order) - ("lora_free" in order)
    main_rows["reference_uncertain"] = [";".join(ref.at[o, "uncertain"]) for o in main_rows.odino]
    main_rows["reference_note"] = [ref.at[o, "note"] for o in main_rows.odino]
    main_rows.sort_values(["kind", "field", "odino"]).to_csv(results / "error_examples.csv", index=False)
    disputed_labels(nhtsa, reference, preds, ids, ref).to_csv(results / "disputed_labels.csv", index=False)

    validity = pd.DataFrame([{"system": s, "display": SYSTEMS[s][0], "valid": sum(p is not None for p in preds[s]),
                              "n": len(ids), **{f"error: {e}": errors[s].count(e) for e in sorted(set(errors[s]) - {""})}}
                             for s in order]).fillna(0)
    validity.to_csv(results / "validity.csv", index=False)
    how = {"keyword": "CPU, batch 1", "tfidf": "CPU, batch 1", "tfidf_full": "CPU, batch 1", "distilbert": "GPU, batch 1",
           "qwen05_zs": "GPU, batched wall time / items (batch 16)", "lora_free": "GPU, batch 1 (Hugging Face generate)",
           "lora": "GPU, batch 1 (Hugging Face generate)", "qwen3_zs": "GPU, Ollama, one request at a time",
           "qwen3_fs": "GPU, Ollama, one request at a time", "llama32_fs": "GPU, Ollama, one request at a time"}
    how = {s: {"how": how[s]} for s in order}
    latency_table(lat, how).to_csv(results / "latency.csv", index=False)

    if "lora_history" in info:
        pd.DataFrame(info.pop("lora_history")).to_csv(results / "lora_training.csv", index=False)
    if "history" in info.get("distilbert", {}):
        pd.DataFrame(info["distilbert"].pop("history")).to_csv(results / "distilbert_training.csv", index=False)

    # test items: structured fields, reference labels and why each was sampled (no narrative text)
    items = test[["odino", "received", "stratum", "crash", "fire", "injured", "deaths"]].copy()
    items["received"] = items["received"].dt.date.astype(str)
    items["nhtsa_components"] = test["components"].map(lambda xs: ";".join(xs))
    items["narrative_chars"] = test["narrative"].str.len()
    items = items.rename(columns={c: f"nhtsa_{c}" for c in ("crash", "fire", "injured", "deaths")})
    for k in ("components", "crash", "fire", "injured", "deaths"):
        items[f"ref_{k}"] = [";".join(r[k]) if k == "components" else r[k] for r in reference]
    items["ref_uncertain"] = [";".join(u) for u in uncertain]
    items.to_csv(results / "test_items.csv", index=False)

    comp_df = pd.DataFrame(comp.rows)
    comp_df.to_csv(results / "compute_log.csv", index=False)
    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quick": args.quick,
        "data": {**man, "population": pop},
        "splits": {k: {"n": len(v), "strata": v["stratum"].value_counts().to_dict()} for k, v in splits.items()},
        "sizes": SIZES,
        "systems": {s: SYSTEMS[s][0] for s in order},
        "info": info,
        "compute": {"this_run_gpu_seconds": float(comp_df.loc[comp_df.device == "gpu", "seconds_this_run"].sum()),
                    "this_run_cpu_seconds": float(comp_df.loc[comp_df.device == "cpu", "seconds_this_run"].sum()),
                    "cold_run_gpu_seconds": float(comp_df.loc[comp_df.device == "gpu", "seconds_when_computed"].sum()),
                    "cold_run_cpu_seconds": float(comp_df.loc[comp_df.device == "cpu", "seconds_when_computed"].sum()),
                    "wall_seconds": time.perf_counter() - t_start},
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                **{p: version(p) for p in ("transformers", "peft", "scikit-learn", "pandas", "numpy", "pydantic", "regex")}},
    }
    (results / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    if not args.quick:
        init_mlflow(ROOT)
        for s in order:
            r = scores[(scores.labels == "nhtsa") & (scores.system == s)].iloc[0]
            log_system(s, {"display": SYSTEMS[s][0], "kind": SYSTEMS[s][1], "n_test": len(ids)},
                       {k: r[k] for k in ("macro_field_f1", "exact_match", "valid_rate", "components_f1", "crash_f1", "fire_f1",
                                          "injured_f1", "deaths_f1", "latency_median_s")})
    for p in make_all(results, figures):
        log(f"wrote {p.relative_to(ROOT)}")
    view = scores[scores.labels == "nhtsa"][["display", "macro_field_f1", "exact_match", "components_f1", "crash_f1", "fire_f1",
                                             "injured_f1", "deaths_f1", "valid_rate", "latency_median_s"]]
    print(view.round(3).to_string(index=False))
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
