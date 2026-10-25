"""All report figures, drawn from the result tables in reports/results/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extractlab import plotting
from extractlab.plotting import AXIS, INK, INK_2, KIND_COLOR, MUTED, OUTCOME_COLOR, SERIES

# Takeaway titles, written after reading the results.
TITLES = {
    "scorecard": "Against the NHTSA fields, LoRA-tuned Qwen2.5-0.5B is level with the 3-4B prompted models and has the "
                 "best exact match",
    "label_quality": "The crash, fire, injury and death fields match the narrative in 92-99 of 100 complaints; "
                     "the component lists in only 42",
    "noise": "For qwen3:4b and the LoRA model about two in three disagreements with the NHTSA flags are label noise; "
             "on components about half",
    "two_labels": "Scored against the narrative, every LLM gains and qwen3:4b zero-shot pulls ahead of LoRA (0.92 vs 0.85)",
    "latency": "Classifiers answer in milliseconds; LoRA-0.5B and qwen3:4b both need about 1 s per complaint",
    "families": "The trained classifiers handle UNKNOWN OR OTHER (F1 0.40-0.47) far better than the LLMs (0.09-0.18)",
    "training": "One epoch is enough: the answer-token loss falls from 1.27 to under 0.2 within 25 steps",
}
HIDE = ("lora_free",)  # identical outputs to the constrained LoRA run; shown in the tables only

FIELD_LABEL = {"components": "Components\n(micro F1)", "crash": "Crash", "fire": "Fire", "injured": "Any injury",
               "deaths": "Any death", "exact_match": "Exact match\n(whole record)"}


def _suptitle(fig: plt.Figure, text: str, y: float = 1.0) -> None:
    fig.suptitle(text, x=0.01, y=y, ha="left", fontsize=11.5, fontweight="bold", color=INK)


def _subtitle(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=8.8, color=MUTED, fontweight="normal")


def _kind_legend(fig: plt.Figure, kinds: list[str], y: float = -0.02) -> None:
    handles = [plt.Line2D([], [], marker="o", ls="", color=KIND_COLOR[k], label=k) for k in KIND_COLOR if k in kinds]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, y), fontsize=8.5)


def fig_scorecard(scores: pd.DataFrame, path: Path, labels: str = "nhtsa", title: str | None = None) -> Path:
    """Dot plot with 95% bootstrap intervals: one panel per field, one row per system."""
    s = scores[(scores.labels == labels) & ~scores.system.isin(HIDE)].sort_values("macro_field_f1")
    cols = [("components_f1", "components"), ("crash_f1", "crash"), ("fire_f1", "fire"), ("injured_f1", "injured"),
            ("deaths_f1", "deaths"), ("exact_match", "exact_match")]
    fig, axes = plt.subplots(1, len(cols), figsize=(13, 0.36 * len(s) + 1.6), sharey=True)
    y = np.arange(len(s))
    for ax, (col, key) in zip(axes, cols):
        for yi, (_, r) in zip(y, s.iterrows()):
            c = KIND_COLOR[r["kind"]]
            ax.plot([r[f"{col}_lo"], r[f"{col}_hi"]], [yi, yi], color=c, lw=1.6, alpha=0.55, solid_capstyle="round")
            ax.plot(r[col], yi, "o", color=c, ms=5.5, zorder=3)
            ax.text(1.02, yi, f"{r[col]:.2f}", va="center", ha="left", fontsize=7.2, color=INK_2,
                    transform=ax.get_yaxis_transform())
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(FIELD_LABEL[key], fontsize=9, color=INK_2, fontweight="bold")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, s["display"])
    fig.subplots_adjust(wspace=0.32)
    _suptitle(fig, title or TITLES["scorecard"], y=1.04)
    fig.text(0.01, 0.985, "Dots: point estimate; lines: 95% bootstrap interval over complaints (2,000 resamples). "
             "Systems sorted by mean F1 over the five fields.", fontsize=8.5, color=MUTED, ha="left")
    _kind_legend(fig, s["kind"].unique().tolist(), y=-0.08)
    plotting.save(fig, path)
    return path


def fig_label_quality(lq: pd.DataFrame, path: Path) -> Path:
    """Per field: share of test complaints where the NHTSA field matches the reference label, and the two error types."""
    d = lq[lq.subset == "all"].set_index("field").loc[["components", "crash", "fire", "injured", "deaths"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(d))[::-1]
    names = [FIELD_LABEL[f].replace("\n(micro F1)", "") for f in d.index]
    bars = a1.barh(y, d["item_agreement"], color=SERIES[0], height=0.6)
    for b, v, n in zip(bars, d["item_agreement"], d["items"]):
        a1.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=8, color=INK_2)
    a1.set_yticks(y, names)
    a1.set_xlim(0, 1.1)
    a1.set_xlabel("Share of test complaints where the NHTSA field equals the reference label")
    a1.grid(axis="y", visible=False)
    _subtitle(a1, "Agreement per complaint (components: the whole family set)")
    h = 0.38
    b1 = a2.barh(y + h / 2, d["nhtsa_yes_narrative_no"], height=h, color=SERIES[7], label="NHTSA says yes, narrative does not")
    b2 = a2.barh(y - h / 2, d["nhtsa_no_narrative_yes"], height=h, color=SERIES[2], label="narrative says yes, NHTSA does not")
    for bars_ in (b1, b2):
        for b in bars_:
            a2.text(b.get_width() + 0.3, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=7.5, color=INK_2)
    a2.set_yticks(y, names)
    a2.set_xlabel("Decisions (components: one per family and complaint)")
    a2.grid(axis="y", visible=False)
    a2.legend(loc="lower right", fontsize=7.8)
    _subtitle(a2, "Disagreements by direction")
    _suptitle(fig, TITLES["label_quality"], y=1.06)
    fig.tight_layout()
    plotting.save(fig, path)
    return path


def fig_noise(summary: pd.DataFrame, scores: pd.DataFrame, path: Path) -> Path:
    """Stacked bars: each system's disagreements with the NHTSA fields, split into label noise and model error."""
    skip = HIDE + ("qwen05_zs",)
    order = scores[(scores.labels == "nhtsa") & ~scores.system.isin(skip)].sort_values("macro_field_f1")[["system", "display"]]
    groups = [("components", "Component families (one decision per family and complaint)"),
              ("flags", "Crash, fire, any-injury and any-death flags")]
    summary = summary.copy()
    summary["group"] = np.where(summary["field"] == "components", "components", "flags")
    agg = summary.groupby(["system", "group"])[["label noise", "model error"]].sum()
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.36 * len(order) + 1.7), sharey=True)
    y = np.arange(len(order))
    for ax, (g, title) in zip(axes, groups):
        noise = [int(agg.loc[(s, g), "label noise"]) if (s, g) in agg.index else 0 for s in order["system"]]
        err = [int(agg.loc[(s, g), "model error"]) if (s, g) in agg.index else 0 for s in order["system"]]
        ax.barh(y, err, color=OUTCOME_COLOR["model error"], height=0.62,
                label="model error: the NHTSA field agrees with the narrative, the model does not")
        ax.barh(y, noise, left=err, color=OUTCOME_COLOR["label noise"], height=0.62,
                label="label noise: the model agrees with the narrative, the NHTSA field does not")
        for yi, e, n in zip(y, err, noise):
            ax.text(e + n + 0.5, yi, f"{e} + {n}  ({n / max(1, e + n):.0%} noise)", va="center", fontsize=7.4, color=INK_2)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK_2)
        ax.set_xlabel("Decisions where the model disagrees with the NHTSA field")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(1, max(np.add(err, noise))) * 1.45)
    axes[0].set_yticks(y, order["display"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.13), fontsize=8.2)
    _suptitle(fig, TITLES["noise"], y=1.075)
    fig.text(0.01, 1.02, "100 test complaints; the narrative is represented by the reference labels. Qwen2.5-0.5B zero-shot "
             "(322 and 108 disagreements) is left out for scale.", fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout()
    plotting.save(fig, path)
    return path


def fig_two_labels(scores: pd.DataFrame, path: Path) -> Path:
    """Dumbbell: mean field F1 and exact match scored against the NHTSA fields vs against the reference labels."""
    a = scores[(scores.labels == "nhtsa") & ~scores.system.isin(HIDE)].set_index("system")
    b = scores[(scores.labels == "reference") & ~scores.system.isin(HIDE)].set_index("system")
    order = a.sort_values("macro_field_f1").index
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.34 * len(order) + 1.4), sharey=True)
    y = np.arange(len(order))
    for ax, col, title in zip(axes, ["macro_field_f1", "exact_match"], ["Mean F1 over the five fields", "Exact match (whole record)"]):
        for yi, s in zip(y, order):
            ax.plot([a.at[s, col], b.at[s, col]], [yi, yi], color=AXIS, lw=1.5, zorder=1)
        ax.plot(a.loc[order, col], y, "o", color=SERIES[0], label="scored against the NHTSA fields", zorder=2)
        ax.plot(b.loc[order, col], y, "D", color=SERIES[1], ms=5, label="scored against the reference labels (narrative)", zorder=3)
        ax.set_xlim(0, 1 if col == "macro_field_f1" else 0.6)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK_2)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, a.loc[order, "display"])
    axes[1].legend(loc="lower right", fontsize=7.8)
    _suptitle(fig, TITLES["two_labels"], y=1.03)
    fig.tight_layout()
    plotting.save(fig, path)
    return path


# Label offsets (points) for the scatter, so that close systems stay readable.
_OFFSETS = {"qwen3_zs": (8, 4), "qwen3_fs": (8, -11), "lora": (-10, 9), "llama32_fs": (-12, -13), "tfidf_full": (8, 2),
            "tfidf": (8, -10), "keyword": (8, 4), "distilbert": (8, -8), "qwen05_zs": (-14, 8)}
_ALIGN = {"lora": "right", "llama32_fs": "right", "qwen05_zs": "right"}


def fig_latency(scores: pd.DataFrame, latency: pd.DataFrame, path: Path) -> Path:
    """Left: median and p95 latency per complaint (log scale). Right: median latency against mean field F1."""
    s = scores[(scores.labels == "nhtsa") & ~scores.system.isin(HIDE)].set_index("system")
    lat = latency.set_index("system")
    order = lat.loc[s.index].sort_values("median_s").index
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 0.36 * len(order) + 1.8), gridspec_kw={"width_ratios": [1, 1.2]})
    y = np.arange(len(order))
    for yi, x in zip(y, order):
        c = KIND_COLOR[s.at[x, "kind"]]
        med, p95 = lat.at[x, "median_s"], lat.at[x, "p95_s"]
        a1.plot([med, p95], [yi, yi], color=c, lw=1.5, alpha=0.6)
        a1.plot(med, yi, "o", color=c, ms=6)
        a1.plot(p95, yi, "|", color=c, ms=9, mew=1.5)
        label = f"{med * 1000:,.0f} ms" if med < 1 else f"{med:.2f} s"
        a1.text(p95 * 1.35, yi, label, va="center", fontsize=7.4, color=INK_2)
    a1.set_xscale("log")
    a1.set_xlim(5e-4, 20)
    a1.set_yticks(y, s.loc[order, "display"])
    a1.set_xlabel("Seconds per complaint (log scale); dot = median, tick = p95")
    a1.grid(axis="y", visible=False)
    _subtitle(a1, "One request at a time on a laptop; classifiers on CPU except DistilBERT;\n"
                  "Qwen2.5-0.5B zero-shot: batched wall time per complaint (16 per batch)")
    for x in order:
        a2.plot(lat.at[x, "median_s"], s.at[x, "macro_field_f1"], "o", color=KIND_COLOR[s.at[x, "kind"]], ms=7)
        dx, dy = _OFFSETS.get(x, (6, 3))
        a2.annotate(s.at[x, "display"], (lat.at[x, "median_s"], s.at[x, "macro_field_f1"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.4, color=INK_2, ha=_ALIGN.get(x, "left"))
    a2.set_xscale("log")
    a2.set_xlim(5e-4, 20)
    a2.set_xlabel("Median seconds per complaint (log scale)")
    a2.set_ylabel("Mean F1 over the five fields (NHTSA labels)")
    _subtitle(a2, "Quality against latency")
    _suptitle(fig, TITLES["latency"], y=1.03)
    _kind_legend(fig, s["kind"].unique().tolist(), y=-0.06)
    fig.tight_layout()
    plotting.save(fig, path)
    return path


def fig_families(fam: pd.DataFrame, systems: list[str], names: dict[str, str], path: Path) -> Path:
    """Heatmap of per-family F1 against the NHTSA fields for selected systems (families with support >= 3)."""
    d = fam[(fam.labels == "nhtsa") & fam.system.isin(systems)]
    sup = d[d.system == systems[0]].set_index("family")["support"]
    fams = sup[sup >= 3].sort_values(ascending=False).index.tolist()
    mat = d.pivot(index="family", columns="system", values="f1").loc[fams, systems]
    fig, ax = plt.subplots(figsize=(1.25 * len(systems) + 3.5, 0.32 * len(fams) + 1.6))
    im = ax.imshow(mat.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iat[i, j]
            ax.text(j, i, "-" if np.isnan(val) else f"{val:.2f}", ha="center", va="center", fontsize=7.4,
                    color="white" if val == val and val > 0.6 else INK_2)
    ax.set_xticks(range(len(systems)), [names[s].replace(", ", "\n") for s in systems], fontsize=7.8)
    ax.set_yticks(range(len(fams)), [f"{f} ({sup[f]})" for f in fams], fontsize=7.8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("F1 against the NHTSA family", fontsize=8)
    _subtitle(ax, "Family (test complaints listing it in the NHTSA fields); 3-24 complaints per family, so scores are rough")
    _suptitle(fig, TITLES["families"], y=1.02)
    plotting.save(fig, path)
    return path


def fig_training(hist: pd.DataFrame, meta: dict, path: Path) -> Path:
    """LoRA training loss (answer tokens only) by step."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(hist["step"], hist["loss"], color=SERIES[1], marker="o", ms=3)
    ax.set_xlabel("Optimizer step (batch of 8 complaints)")
    ax.set_ylabel("Cross-entropy on answer tokens")
    ax.set_ylim(bottom=0)
    lo = meta.get("info", {}).get("lora", {})
    if lo:
        _subtitle(ax, f"{lo['examples']:,} complaints, 1 epoch, {lo['trainable_params'] / 1e6:.1f}M trainable parameters, "
                      f"{lo['train_seconds']:.0f} s on a laptop GPU")
    _suptitle(fig, TITLES["training"], y=1.04)
    plotting.save(fig, path)
    return path


def make_all(results: Path, figures: Path) -> list[Path]:
    """Draw every figure from the CSVs in ``results``."""
    plotting.apply_style()
    scores = pd.read_csv(results / "scores.csv")
    meta = json.loads((results / "run_metadata.json").read_text())
    names = dict(zip(scores.system, scores.display))
    out = [
        fig_scorecard(scores, figures / "01_scorecard.png"),
        fig_label_quality(pd.read_csv(results / "label_quality.csv"), figures / "02_label_quality.png"),
        fig_noise(pd.read_csv(results / "noise_vs_error_summary.csv"), scores, figures / "03_noise_vs_error.png"),
        fig_two_labels(scores, figures / "04_two_label_sets.png"),
        fig_latency(scores, pd.read_csv(results / "latency.csv"), figures / "05_latency.png"),
    ]
    fam_systems = [s for s in ("tfidf_full", "distilbert", "llama32_fs", "qwen3_zs", "lora") if s in names]
    out.append(fig_families(pd.read_csv(results / "per_family.csv"), fam_systems, names, figures / "06_per_family.png"))
    if (results / "lora_training.csv").exists():
        out.append(fig_training(pd.read_csv(results / "lora_training.csv"), meta, figures / "07_lora_training.png"))
    return out
