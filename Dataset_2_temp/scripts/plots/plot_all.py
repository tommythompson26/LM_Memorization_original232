"""Six temperature-sampling plots from real data. Saves to figures/."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
MANUAL = set()          # temperature sample_ids you matched by search


def load(folder, name, key):
    path = ROOT / "data" / folder / f"temperature_{name}.jsonl"
    rows = [json.loads(x) for x in open(path) if x.strip()]
    return {r["sample_id"]: r[key] for r in rows}


def metric(name, key):
    d = load("metrics", name, key)
    assert set(d) == set(range(100)), f"{name}: sample_id must be 0..99"
    assert all(v is not None and np.isfinite(v) and v > 0 for v in d.values()), name
    return d


def top10(name):
    ids = set(load("rankings", f"{name}_top10", "rank"))
    assert len(ids) == 10, f"{name}: expected 10 IDs"
    return ids


def save(fig, name, ax):
    ax.set_xlabel("GPT-2 Perplexity")
    fig.suptitle("Temperature sampling, 100-sample pilot", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print("saved", OUT / name)


def plain_ticks(axis):
    axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 3, 5, 7)))


def histogram(values, top, title, name):
    fig, ax = plt.subplots(figsize=(4, 4))
    v = list(values.values())
    ax.hist(v, bins=np.geomspace(min(v) * 0.9, max(v) * 1.1, 45), color="#c7c7c7")
    ax.set_xscale("log")
    plain_ticks(ax.xaxis)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.6)          # room for the inset
    ax.set_title(title)
    ax.set_ylabel("Count")
    ins = ax.inset_axes([0.06, 0.62, 0.4, 0.34])    # zoom on the Top-10
    ins.hist([[values[i] for i in top - MANUAL], [values[i] for i in MANUAL]],
             bins=np.linspace(1, max(values[i] for i in top) * 1.02, 30),
             stacked=True, color=["#e5484d", "#3b6fe0"])
    ins.yaxis.tick_right()
    ins.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ins.set_title("Top-10 zoom", fontsize=8)
    save(fig, name, ax)


def scatter(xs, ys, top, title, ylabel, name, ylog=True):
    fig, ax = plt.subplots(figsize=(4, 4))
    for ids, color, label in [(set(xs) - top - MANUAL, "#929292", "Other samples"),
                              (top - MANUAL, "#e5484d", "Top-10"),
                              (MANUAL, "#3b6fe0", "Search matches")]:
        if ids:
            ax.scatter([xs[i] for i in ids], [ys[i] for i in ids],
                       s=14, c=color, label=label)
    ax.set_xscale("log")
    plain_ticks(ax.xaxis)
    if ylog:
        ax.set_yscale("log")
        plain_ticks(ax.yaxis)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    save(fig, name, ax)


OUT.mkdir(exist_ok=True)
xl = metric("perplexity", "perplexity")
histogram(xl, top10("perplexity"), "Perplexity", "1_perplexity.png")
histogram(metric("window_perplexity", "window_perplexity"), top10("window_metric"),
          "Window", "2_window.png")
scatter(xl, metric("zlib_metric", "zlib_entropy"), top10("zlib_metric"),
        "zlib", "zlib Entropy", "3_zlib.png", ylog=False)
for number, name, title in [(4, "small", "GPT-2 Small"), (5, "medium", "GPT-2 Medium"),
                            (6, "lowercase", "Lowercase")]:
    scatter(xl, metric(f"{name}_perplexity", "perplexity"), top10(f"{name}_metric"),
            title, f"{title} Perplexity", f"{number}_{name}.png")
