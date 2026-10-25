"""Non-generative baselines that produce the same record: keyword rules, TF-IDF + logistic regression, and a
DistilBERT multi-label classifier.

The classifiers predict 24 binary labels (20 component families, crash, fire, any injury, any death). Thresholds are
tuned per label on the validation split; a record keeps the (at most three) families above threshold, or the most
likely family when none is, and reports a count of 1 when the injury or death label fires (1 is by far the most
common count among positive complaints).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from extractlab.schema import FAMILY_NAMES, MAX_COMPONENTS, OTHER

LABELS = [f"component:{f}" for f in FAMILY_NAMES] + ["crash", "fire", "injured", "deaths"]
N_FAM = len(FAMILY_NAMES)


def label_matrix(df: pd.DataFrame) -> np.ndarray:
    """(n, 24) 0/1 matrix of the NHTSA fields."""
    y = np.zeros((len(df), len(LABELS)), dtype=np.float32)
    for i, r in enumerate(df.itertuples()):
        for f in r.components:
            y[i, FAMILY_NAMES.index(f)] = 1
        y[i, N_FAM:] = [bool(r.crash), bool(r.fire), r.injured > 0, r.deaths > 0]
    return y


def records_from_probs(probs: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    """Turn label probabilities into extraction records."""
    out = []
    for p in probs:
        fam = p[:N_FAM]
        on = [j for j in np.argsort(-fam, kind="stable") if fam[j] >= thresholds[j]][:MAX_COMPONENTS]
        if not on:
            on = [int(np.argmax(fam))]
        comps = [FAMILY_NAMES[j] for j in sorted(on)]
        flags = p[N_FAM:] >= thresholds[N_FAM:]
        out.append({"components": comps, "crash": bool(flags[0]), "fire": bool(flags[1]),
                    "injured": int(flags[2]), "deaths": int(flags[3])})
    return out


def _f1(y: np.ndarray, p: np.ndarray) -> float:
    tp = float((y * p).sum())
    denom = float(y.sum() + p.sum())
    return 2 * tp / denom if denom else 0.0


def tune_thresholds(probs: np.ndarray, y: np.ndarray, min_pos: int = 5,
                    grid: np.ndarray = np.round(np.arange(0.05, 0.96, 0.05), 2)) -> np.ndarray:
    """Per-label threshold maximising validation F1 (0.5 for labels with fewer than ``min_pos`` positives)."""
    th = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        if y[:, j].sum() >= min_pos:
            scores = [_f1(y[:, j], (probs[:, j] >= t).astype(float)) for t in grid]
            th[j] = grid[int(np.argmax(scores))]
    return th


# --------------------------------------------------------------------------- keyword rules

_HYPOTHETICAL = re.compile(r"\b(could|might|would|risk|avoid\w*|almost|nearly|prevent\w*|potential\w*|possib\w*|fear\w*)\b", re.I)
_NEGATION = re.compile(r"\b(?:no|not|without|never|zero|nor)\b(?:\W+\w+){0,2}\W*$", re.I)
_FLAG_PATTERNS = {
    "crash": re.compile(r"\b(crash\w*|collid\w*|collision|rear[- ]ended|accident|struck|hit (?:a|an|the|another|my)\b)", re.I),
    "fire": re.compile(r"\b(fire|flames?|engulfed|burned (?:up|down))\b", re.I),
    "injured": re.compile(r"\b(injur\w*|hurt|hospital\w*|fractur\w*|bruis\w*|concussion|whiplash|burns|broken (?:arm|leg|wrist|rib|nose|bone)s?)\b", re.I),
    "deaths": re.compile(r"\b(died|killed|deceased|fatal\w*|passed away)\b", re.I),
}
_FAMILY_PATTERNS = {
    "AIR BAGS": r"air ?bags?|\bsrs\b",
    "BACK OVER PREVENTION": r"(?:rear|backup|back-up|reverse|rearview|rear-view|back up) ?(?:view )?camera|parking sensor|backup sensor",
    "ELECTRICAL SYSTEM": r"electrical|wiring|infotainment|touch ?screen|\bradio\b|software|key ?fob|instrument (?:cluster|panel)|12 ?v(?:olt)? battery|\bbattery\b|autopilot|self[- ]driving|\bfsd\b",
    "ENGINE": r"\bengine\b|coolant|overheat\w*|\boil\b|\bstall\w*|misfir\w*|cylinder|turbo",
    "FORWARD COLLISION AVOIDANCE": r"(?:automatic )?emergency brak\w*|automatic brak\w*|auto brak\w*|collision (?:warning|avoidance|mitigation)|phantom brak\w*|\baeb\b|pre-?collision",
    "FUEL/PROPULSION SYSTEM": r"\bfuel\b|gas (?:leak|tank|smell|odor)|charg\w*|hybrid|high[- ]voltage|\bev battery",
    "LANE DEPARTURE": r"lane (?:keep\w*|departure|assist|centering)|blind ?spot",
    "LATCHES/LOCKS/LINKAGES": r"latch\w*|door lock\w*|door handle|tailgate|liftgate|\block(?:s|ed)?\b",
    "LIGHTING": r"head ?lights?|tail ?lights?|turn signal|brake lights?|light bulb|high beams?|daytime running",
    "POWER TRAIN": r"transmission|shift\w*|\bgears?\b|\baxle|drive ?shaft|differential|\bcvt\b|clutch",
    "SEAT BELTS": r"seat ?belts?|buckle",
    "SEATS": r"\bseats?\b(?! ?belt)",
    "SERVICE BRAKES": r"\bbrak(?:e|es|ing)\b(?! lights?)|\babs\b|parking brake",
    "STEERING": r"steer\w*|tie rod",
    "STRUCTURE": r"\bframe\b|\brust\w*|corro\w*|bumper|\bhood\b|pillar|\btrim\b|subframe|\bpaint\b",
    "SUSPENSION": r"suspension|control arm|ball joint|\bstruts?\b|shocks?\b|\bsprings?\b|sway bar",
    "VEHICLE SPEED CONTROL": r"accelerat\w*|cruise control|throttle|gas pedal",
    "VISIBILITY": r"windshield|wipers?|mirrors?|\bwindows?\b|sun ?roof|moon ?roof|defrost\w*|\bhvac\b|air condition\w*|\bglass\b",
    "WHEELS AND TIRES": r"\btires?\b|\btyres?\b|(?<!steering )\bwheels?\b|lug nut|wheel stud",
}
_FAMILY_RX = {f: re.compile(p, re.I) for f, p in _FAMILY_PATTERNS.items()}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+", text) if s]


def _flag(sentences: list[str], rx: re.Pattern) -> bool:
    """True when a keyword occurs in a sentence without hypothetical wording and is not negated just before it."""
    for s in sentences:
        if _HYPOTHETICAL.search(s):
            continue
        for m in rx.finditer(s):
            if not _NEGATION.search(s[max(0, m.start() - 40): m.start()]):
                return True
    return False


def keyword_record(narrative: str) -> dict:
    """Rule baseline: crash / fire / injury / death flags from keywords (see ``_flag``); up to three families with
    the most keyword hits (none -> UNKNOWN OR OTHER)."""
    sents = _sentences(narrative)
    flags = {k: _flag(sents, rx) for k, rx in _FLAG_PATTERNS.items()}
    hits = {f: len(rx.findall(narrative)) for f, rx in _FAMILY_RX.items()}
    ranked = [f for f in sorted(hits, key=lambda f: (-hits[f], FAMILY_NAMES.index(f))) if hits[f] > 0][:MAX_COMPONENTS]
    comps = [f for f in FAMILY_NAMES if f in ranked] or [OTHER]
    return {"components": comps, "crash": flags["crash"], "fire": flags["fire"],
            "injured": int(flags["injured"]), "deaths": int(flags["deaths"])}


# --------------------------------------------------------------------------- TF-IDF + logistic regression


def tfidf_lr(train_texts: list[str], y_train: np.ndarray, C: float = 4.0, seed: int = 0):
    """One-vs-rest logistic regression on word 1-2-gram TF-IDF (class-balanced, liblinear, 2 jobs)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, strip_accents="unicode")
    x = vec.fit_transform(train_texts).tocsr()
    x.sum_duplicates()  # canonical CSR: joblib hands workers a read-only copy that liblinear must not re-sort
    x.sort_indices()
    clf = OneVsRestClassifier(LogisticRegression(C=C, class_weight="balanced", solver="liblinear", random_state=seed), n_jobs=2)
    keep = y_train.sum(axis=0) > 0  # labels absent from training get probability 0
    clf.fit(x, y_train[:, keep])

    def predict(texts: list[str]) -> np.ndarray:
        p = np.zeros((len(texts), y_train.shape[1]), dtype=np.float32)
        p[:, keep] = clf.predict_proba(vec.transform(texts))
        return p

    return predict


# --------------------------------------------------------------------------- DistilBERT multi-label


@dataclass(frozen=True)
class BertSettings:
    model_id: str = "distilbert-base-uncased"
    max_length: int = 512
    epochs: int = 3
    batch_size: int = 16
    lr: float = 1e-4  # encoder
    head_lr: float = 1e-3  # freshly initialised classification head
    warmup_frac: float = 0.06
    weight_decay: float = 0.01
    seed: int = 0


def _dev() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batches(enc: dict, idx: np.ndarray, pad_id: int):
    seqs = [enc["input_ids"][i] for i in idx]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, : len(s)] = torch.tensor(s)
        mask[r, : len(s)] = 1
    return ids, mask


@torch.no_grad()
def bert_predict(model, tok, texts: list[str], max_length: int, batch_size: int = 64) -> np.ndarray:
    """Sigmoid probabilities for every label (length-sorted batches, original order restored)."""
    dev = _dev()
    model.eval()
    enc = tok(texts, truncation=True, max_length=max_length)
    order = np.argsort([len(x) for x in enc["input_ids"]], kind="stable")
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s: s + batch_size]
        ids, mask = _batches(enc, idx, tok.pad_token_id)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
        out[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def train_bert(cfg: BertSettings, train_texts: list[str], y_train: np.ndarray, val_texts: list[str], y_val: np.ndarray,
               out_dir: Path, select, log=print) -> tuple[Path, list[dict]]:
    """Fine-tune DistilBERT with a 24-way sigmoid head; keeps the epoch with the best ``select(val_probs)`` score.

    The head gets a 10x higher learning rate: with 24 sparse sigmoid labels and ~280 steps, a single 5e-5 rate left
    the model close to predicting the label base rates (validation mean field F1 0.20 at threshold 0.5).

    Cached: when ``out_dir`` already holds a finished run, nothing is recomputed.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    done = out_dir / "history.json"
    if done.exists():
        return out_dir, json.loads(done.read_text())["history"]
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = _dev()
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_id, num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={lab: i for i, lab in enumerate(LABELS)}).to(dev)
    enc = tok(train_texts, truncation=True, max_length=cfg.max_length)
    y_t = torch.tensor(y_train)
    head = [p for n, p in model.named_parameters() if n.startswith(("pre_classifier", "classifier"))]
    body = [p for n, p in model.named_parameters() if not n.startswith(("pre_classifier", "classifier"))]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg.lr}, {"params": head, "lr": cfg.head_lr}], weight_decay=cfg.weight_decay)
    n_batches = int(np.ceil(len(train_texts) / cfg.batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_frac * cfg.epochs * n_batches), cfg.epochs * n_batches)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history, best = [], -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = rng.permutation(len(train_texts))
        total = 0.0
        for b in range(n_batches):
            idx = perm[b * cfg.batch_size: (b + 1) * cfg.batch_size]
            ids, mask = _batches(enc, idx, tok.pad_token_id)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
            loss = loss_fn(logits.float(), y_t[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        train_s = time.perf_counter() - t0
        val_probs = bert_predict(model, tok, val_texts, cfg.max_length)
        score = float(select(val_probs))
        history.append({"epoch": epoch, "train_loss": total / n_batches, "val_score": score, "train_s": train_s})
        log(f"  distilbert epoch {epoch}: loss {total / n_batches:.4f}, val macro field F1 {score:.3f} ({train_s:.0f} s)")
        if score > best:
            best = score
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
    done.write_text(json.dumps({"settings": asdict(cfg), "history": history}, indent=2))
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out_dir, history


def load_bert(model_dir: Path):
    """Fine-tuned model (eval mode, default device) and tokenizer."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    return AutoModelForSequenceClassification.from_pretrained(model_dir).to(_dev()).eval(), tok
