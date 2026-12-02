"""Figures and tables for Chapters 4 and 5.

Everything is built from the saved prediction and score files, so any figure
can be redrawn from the run behind it. The styling follows the thesis (a
Times-like serif and the same blue).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import FIG_DIR, POLARITIES

BLUE = "#1F3864"
ACCENT = "#2E5C9E"
LIGHT = "#9BB3D4"
GRID = "#D9E1EF"
RED = "#C00000"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved {path}")
    return path


# ---- Chapter 4: EDA ----
def plot_polarity_distribution(stats_by_split: Dict[str, dict], dataset: str,
                               name: Optional[str] = None):
    """Class balance in each split (Section 4.3)."""
    import matplotlib.pyplot as plt
    import numpy as np

    splits = list(stats_by_split)
    x = np.arange(len(POLARITIES))
    width = 0.8 / max(len(splits), 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, sp in enumerate(splits):
        counts = stats_by_split[sp].get("polarity_counts", {})
        vals = [counts.get(p, 0) for p in POLARITIES]
        ax.bar(x + i * width, vals, width,
               label=sp, color=[BLUE, ACCENT, LIGHT][i % 3])
    ax.set_xticks(x + width * (len(splits) - 1) / 2)
    ax.set_xticklabels(POLARITIES)
    ax.set_ylabel("aspect count")
    ax.set_title(f"Polarity distribution - {dataset}")
    ax.legend(frameon=False)
    _style(ax)
    return _save(fig, name or f"fig_polarity_{dataset}.png")


def plot_aspects_per_sentence(stats_by_split: Dict[str, dict], dataset: str,
                              name: Optional[str] = None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (sp, st) in enumerate(stats_by_split.items()):
        dist = st.get("aspects_per_sentence", {})
        keys = sorted(int(k) for k in dist)
        ax.plot(keys, [dist[str(k)] if str(k) in dist else dist.get(k, 0) for k in keys],
                marker="o", label=sp, color=[BLUE, ACCENT, LIGHT][i % 3])
    ax.set_xlabel("aspects per sentence")
    ax.set_ylabel("sentences")
    ax.set_title(f"Aspects per sentence - {dataset}")
    ax.legend(frameon=False)
    _style(ax)
    return _save(fig, name or f"fig_aspects_{dataset}.png")


# ---- Chapter 5: the main figure ----
def plot_learning_curve(points: Sequence[dict],
                        baselines: Optional[Dict[str, float]] = None,
                        dataset: str = "",
                        metric: str = "pair_f1",
                        name: Optional[str] = None):
    """F1 vs number of labelled examples, with C0 drawn as reference lines.

    `points` entries: {"n_labelled": int, "value": float, "config": "C2"|"C3"}
    The whole comparison in Section 5.3 is built around this figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    by_cfg: Dict[str, List[dict]] = {}
    for p in points:
        by_cfg.setdefault(p.get("config", "C"), []).append(p)

    colours = {"C1": LIGHT, "C2": ACCENT, "C3": BLUE}
    for cfg_name, pts in sorted(by_cfg.items()):
        pts = sorted(pts, key=lambda d: d["n_labelled"])
        ax.plot([p["n_labelled"] for p in pts], [p["value"] for p in pts],
                marker="o", linewidth=2, label=cfg_name,
                color=colours.get(cfg_name, ACCENT))

    # symlog so the zero-shot point (n=0) still fits on a log-style axis
    # without suggesting negative counts
    xmax = max([p["n_labelled"] for p in points] + [1])
    ax.set_xscale("symlog", linthresh=1, linscale=0.6)
    ax.set_xlim(-0.15, xmax * 1.6)

    if baselines:
        for i, (nm, val) in enumerate(baselines.items()):
            ax.axhline(val, linestyle="--", linewidth=1.3,
                       color=[RED, "#7F2020"][i % 2])
            ax.text(xmax * 1.65, val, f"{nm}", va="center",
                    fontsize=9, color=[RED, "#7F2020"][i % 2])

    ax.set_xlabel("labelled training examples")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(f"Supervision vs {metric.replace('_',' ')}" + (f" - {dataset}" if dataset else ""))
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    return _save(fig, name or f"fig_learning_curve_{dataset or 'all'}.png")


def plot_config_comparison(df, metric: str = "pair_f1", slice_name: str = "overall",
                           name: Optional[str] = None):
    """Bar chart across configurations for one slice."""
    import matplotlib.pyplot as plt

    sub = df[df["slice"] == slice_name].sort_values(metric)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(sub) + 2))
    ax.barh(sub["run"], sub[metric], color=BLUE, height=0.6)
    for y, v in zip(range(len(sub)), sub[metric]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel(metric.replace("_", " "))
    ax.set_title(f"{metric.replace('_',' ')} by configuration ({slice_name})")
    ax.set_xlim(0, min(1.0, float(sub[metric].max()) * 1.18 + 0.02))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _save(fig, name or f"fig_comparison_{slice_name}_{metric}.png")


def plot_multi_aspect_gap(df, metric: str = "pair_f1", name: Optional[str] = None):
    """Overall vs multi-aspect side by side - this is what answers RQ4."""
    import matplotlib.pyplot as plt
    import numpy as np

    runs = sorted(df["run"].unique())
    overall, multi = [], []
    for r in runs:
        o = df[(df["run"] == r) & (df["slice"] == "overall")][metric]
        m = df[(df["run"] == r) & (df["slice"] == "multi_aspect")][metric]
        overall.append(float(o.iloc[0]) if len(o) else 0.0)
        multi.append(float(m.iloc[0]) if len(m) else 0.0)

    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(runs)), 4.5))
    ax.bar(x - 0.2, overall, 0.4, label="overall", color=LIGHT)
    ax.bar(x + 0.2, multi, 0.4, label="multi-aspect", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(runs, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title("Performance drop on multi-aspect sentences")
    ax.legend(frameon=False)
    _style(ax)
    return _save(fig, name or f"fig_multi_aspect_{metric}.png")


def plot_parse_failures(df, name: Optional[str] = None):
    """How often the output could not be parsed - a cost the encoders do not have."""
    import matplotlib.pyplot as plt

    sub = df[(df["slice"] == "overall") & (df["parse_failure_rate"] > 0)]
    if sub.empty:
        print("no parse failures recorded")
        return None
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(sub) + 2))
    ax.barh(sub["run"], sub["parse_failure_rate"] * 100, color=RED, height=0.55)
    ax.set_xlabel("unparseable output (%)")
    ax.set_title("Parse-failure rate by generative configuration")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _save(fig, name or "fig_parse_failures.png")


def plot_error_categories(cats_by_run: Dict[str, Dict[str, int]], name: Optional[str] = None):
    """Stacked chart of error types for the error analysis (Section 5.5)."""
    import matplotlib.pyplot as plt
    import numpy as np

    cats = ["wrong_polarity", "aspect_missed", "boundary_error",
            "spurious_aspect", "hallucinated_aspect", "unparseable_output"]
    runs = list(cats_by_run)
    bottoms = np.zeros(len(runs))
    palette = [BLUE, ACCENT, LIGHT, "#C9D6E8", "#E8A0A0", RED]

    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(runs)), 5))
    for c, colour in zip(cats, palette):
        vals = np.array([cats_by_run[r].get(c, 0) for r in runs], dtype=float)
        ax.bar(runs, vals, bottom=bottoms, label=c.replace("_", " "), color=colour)
        bottoms += vals
    ax.set_ylabel("errors")
    ax.set_title("Failure modes by configuration")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    _style(ax)
    return _save(fig, name or "fig_error_categories.png")


# ---- tables ----
def results_table(df, slice_name: str = "overall"):
    """The Chapter 5 results table, rounded for the write-up."""
    cols = ["run", "n_examples", "extraction_f1", "polarity_micro_f1",
            "polarity_macro_f1", "pair_f1", "parse_failure_rate"]
    sub = df[df["slice"] == slice_name].copy()
    keep = [c for c in cols if c in sub.columns]
    sub = sub[keep]
    for c in keep:
        if c.endswith(("_f1", "_rate")):
            sub[c] = sub[c].astype(float).round(4)
    return sub.sort_values("pair_f1", ascending=False).reset_index(drop=True)


def to_markdown(df, path: Optional[Path] = None) -> str:
    md = df.to_markdown(index=False)
    if path:
        Path(path).write_text(md, encoding="utf-8")
        print(f"saved {path}")
    return md

def plot_sentence_lengths(records_by_split, dataset: str, name=None):
    """Sentence-length distribution - this is what the tokenizer length cap is based on."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (split, recs) in enumerate(records_by_split.items()):
        lengths = [len(r.sentence.split()) for r in recs]
        if not lengths:
            continue
        ax.hist(lengths, bins=30, alpha=0.55, label=split,
                color=[BLUE, ACCENT, LIGHT][i % 3])
    ax.set_xlabel("sentence length (words)")
    ax.set_ylabel("sentences")
    ax.set_title(f"Sentence-length distribution - {dataset}")
    ax.legend(frameon=False)
    _style(ax)
    return _save(fig, name or f"fig_sentence_length_{dataset}.png")


def plot_confusion(cm, title: str = "", name=None):
    """Polarity confusion matrix with the counts written in."""
    import matplotlib.pyplot as plt
    import numpy as np

    labels = list(cm.keys())
    mat = np.array([[cm[g][p] for p in labels] for g in labels], dtype=float)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title or "Polarity confusion matrix")

    hi = mat.max() if mat.size and mat.max() else 1
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(mat[i, j]), ha="center", va="center",
                    fontsize=11,
                    color="white" if mat[i, j] > hi * 0.55 else BLUE)
    fig.colorbar(im, ax=ax, shrink=0.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return _save(fig, name or "fig_confusion.png")


def plot_seed_variance(summaries, metric: str = "pair_f1", name=None):
    """Mean per configuration with min-max whiskers across seeds.

    summaries: {run_name: absa.stats.seed_summary(...)}
    """
    import matplotlib.pyplot as plt

    runs = [r for r, v in summaries.items() if v]
    if not runs:
        print("no multi-seed runs recorded")
        return None
    means = [summaries[r]["mean"] for r in runs]
    los = [summaries[r]["mean"] - summaries[r]["min"] for r in runs]
    his = [summaries[r]["max"] - summaries[r]["mean"] for r in runs]

    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(runs)), 4.5))
    ax.errorbar(range(len(runs)), means, yerr=[los, his], fmt="o",
                color=BLUE, ecolor=ACCENT, capsize=5, markersize=7)
    ax.set_xticks(range(len(runs)), runs, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title("Spread across random seeds")
    _style(ax)
    return _save(fig, name or f"fig_seed_variance_{metric}.png")
