"""Check that the metric and ranking files agree with each other."""
import math

from common import METRICS, RANKINGS, rows

ln = math.log


def load(folder, name):
    return {r["sample_id"]: r for r in rows(folder / f"dataset1_{name}.jsonl")}


xl = {i: r["perplexity"] for i, r in load(METRICS, "perplexity").items()}
other = {m: load(METRICS, f"{m}_perplexity") for m in ["small", "medium", "lowercase", "window"]}
zl = load(METRICS, "zlib_metric")

formulas = {          # metric: (formula, True if the highest value ranks first)
    "small": (lambda i: ln(other["small"][i]["perplexity"]) / ln(xl[i]), True),
    "medium": (lambda i: ln(xl[i]) / ln(other["medium"][i]["perplexity"]), False),
    "lowercase": (lambda i: ln(other["lowercase"][i]["perplexity"]) / ln(xl[i]), True),
    "window": (lambda i: ln(other["window"][i]["window_perplexity"]), False),
    "zlib": (lambda i: zl[i]["zlib_entropy"] / ln(xl[i]), True),
}

for name, (formula, high_first) in formulas.items():
    saved = load(METRICS, f"{name}_metric")
    bad = [i for i in xl if not math.isclose(formula(i), saved[i][f"{name}_metric"], rel_tol=1e-6)]
    order = sorted(xl, key=formula, reverse=high_first)[:10]
    top = [r["sample_id"] for r in rows(RANKINGS / f"dataset1_{name}_metric_top10.jsonl")]
    print(f"{name:10s} formula mismatches: {len(bad)}   Top-10 matches: {order == top}")

top = [r["sample_id"] for r in rows(RANKINGS / "dataset1_perplexity_top10.jsonl")]
print(f"perplexity Top-10 matches: {sorted(xl, key=xl.get)[:10] == top}")

w = other["window"]
higher = [i for i in xl if w[i]["window_perplexity"] > xl[i]]
print(f"window perplexity above full-text perplexity: {len(higher)} of 100 samples")
print("num_windows below 207:", [i for i in w if w[i]["num_windows"] < 207])