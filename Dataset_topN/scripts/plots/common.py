"""Shared loading, checking and drawing code. Real data only: nothing is filled in."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[2]          # Dataset_topN
METRICS = ROOT / "datasets" / "dataset1" / "metrics"
RANKINGS = ROOT / "datasets" / "dataset1" / "rankings"
OUT = ROOT / "figures"

N = 100                                             # sample_id 0..99
MANUAL = {2, 75}                                    # manual Google-search matches
GREY, DOT, RED, BLUE = "#c7c7c7", "#929292", "#e5484d", "#3b6fe0"
plt.rcParams["font.family"] = "DejaVu Sans"


class DataError(Exception):
    pass


def find(folder, name):
    path = folder / name
    if not path.is_file():
        raise DataError(f"missing file: {path}")
    return path


def rows(path):
    with open(path) as f:
        out = [json.loads(line) for line in f if line.strip()]
    ids = [r["sample_id"] for r in out]
    if len(ids) != len(set(ids)):
        raise DataError(f"duplicate sample_id in {path.name}")
    return out


def scores(filename, key):
    """{sample_id: value} from one metrics file."""
    path = find(METRICS, filename)
    data = rows(path)
    if key not in data[0]:
        raise DataError(f"{path.name} has columns {list(data[0])}, not '{key}'")
    out = {r["sample_id"]: r.get(key) for r in data}
    if set(out) != set(range(N)):
        raise DataError(f"{path.name}: sample_id must be exactly 0..{N - 1}")
    bad = [i for i, v in out.items()
           if not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0]
    if bad:
        raise DataError(f"{path.name}: missing or invalid '{key}' for sample_id {bad}")
    print(f"  {path.name} [{key}]: {N} samples")
    return out


def top10(word):
    path = find(RANKINGS, f"dataset1_{word}_top10.jsonl")
    ids = {r["sample_id"] for r in rows(path)}
    if len(ids) != 10 or not ids <= set(range(N)):
        raise DataError(f"{path.name}: expected 10 valid sample_ids")
    print(f"  {path.name}: 10 selected")
    return ids


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print("  saved", OUT / name)


def histogram(values, top, title, name, ticks, zoom, zoom_ticks):
    groups = [[values[i] for i in sorted(top - MANUAL)],
              [values[i] for i in sorted(MANUAL)]]
    everything = list(values.values())
    lo, hi = min(0.9, min(everything) * 0.95), max(15, max(everything) * 1.1)

    fig, ax = plt.subplots(figsize=(4.0, 4.2))
    counts = ax.hist(everything, bins=np.geomspace(lo, hi, 45), color=GREY)[0]
    ax.set_xscale("log")
    ax.set_xlim(lo * 0.95, hi * 1.6)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_title(title, fontsize=15)
    ax.set_xlabel("GPT-2 Perplexity", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)

    ins = ax.inset_axes([0.025, 0.63, 0.35, 0.35])
    n = ins.hist(groups, bins=np.linspace(*zoom, 30), stacked=True,
                 color=[RED, BLUE])[0]
    tallest = max(1, int(np.max(n)))
    ins.set_xlim(*zoom)
    ins.set_xticks(zoom_ticks, [f"{t:g}" for t in zoom_ticks])
    ins.set_ylim(0, tallest * 1.2)
    ins.set_yticks(sorted({0, tallest}))
    ins.yaxis.tick_right()
    for x, corner in zip(zoom, [(0, 0), (1, 0)]):
        ax.add_artist(ConnectionPatch(xyA=corner, coordsA=ins.transAxes, xyB=(x, 0),
                                      coordsB=ax.transData, color="#888888", lw=0.8,
                                      zorder=1, annotation_clip=False))
    for t in ins.get_xticklabels():
        t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5))

    fig.text(0.5, 0.015, "Our 100-sample pilot. Inset red: Top-10. "
             "Blue: manual Google-search matches.", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, name)


def scatter(xs, ys, top, title, ylabel, name, ylog=True):
    fig, ax = plt.subplots(figsize=(4.0, 4.2))
    for ids, color, size, label in [
            (set(xs) - top - MANUAL, DOT, 10, "Other samples"),
            (top - MANUAL, RED, 22, "Selected (Top-10)"),
            (MANUAL, BLUE, 26, "Manual Google-search matches")]:
        ids = sorted(ids)
        ax.scatter([xs[i] for i in ids], [ys[i] for i in ids], s=size, c=color, label=label)

    xt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 20]
    ax.set_xscale("log")
    ax.set_xlim(min(0.9, min(xs.values()) * 0.9), max(22, max(xs.values()) * 1.1))
    ax.set_xticks(xt, [str(t) for t in xt], fontsize=8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    if ylog:
        yt = [1, 5, 10, 25, 50, 100]
        ax.set_yscale("log")
        ax.set_ylim(min(0.9, min(ys.values()) * 0.9), max(110, max(ys.values()) * 1.1))
        ax.set_yticks(yt, [str(t) for t in yt])
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, fontsize=15)
    ax.set_xlabel("GPT-2 Perplexity", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    fig.legend(loc="lower center", frameon=False, fontsize=8, ncol=2,
               title="Our 100-sample pilot", title_fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, name)


def xl_scores():
    return scores("dataset1_perplexity.jsonl", "perplexity")


def scatter_plot(filename, key, ranking, title, ylabel, out, ylog=True):
    xs, ys, top = xl_scores(), scores(filename, key), top10(ranking)
    if xs == ys:
        raise DataError("y values are identical to XL perplexity: wrong column?")
    scatter(xs, ys, top, title, ylabel, out, ylog)


def run(main):
    try:
        main()
    except (DataError, KeyError, json.JSONDecodeError) as e:
        raise SystemExit(f"NOT PLOTTED: {e!r}")