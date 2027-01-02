"""Recheck the zlib metric against the saved files. Writes nothing.

Uses the saved XL perplexity, which verify_perplexity.py checks.
"""
import json
import math
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "datasets/dataset1"
TOLERANCE = 0.001  # relative


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id(path, field):
    return {r["sample_id"]: r[field] for r in load(path)}


samples = load("samples/topN_samples.jsonl")
xl = by_id("metrics/dataset1_perplexity.jsonl", "perplexity")
saved_size = by_id("metrics/dataset1_zlib_metric.jsonl", "zlib_entropy")
saved_metric = by_id("metrics/dataset1_zlib_metric.jsonl", "zlib_metric")
saved_top10 = [r["sample_id"] for r in load("rankings/dataset1_zlib_metric_top10.jsonl")]

text = {s["sample_id"]: s["text"] for s in samples}
size = {i: len(zlib.compress(t.encode("utf-8"))) for i, t in text.items()}
metric = {i: size[i] / math.log(xl[i]) for i in text}

ids_ok = set(metric) == set(saved_metric)
size_ok = ids_ok and all(size[i] == saved_size[i] for i in size)
metric_ok = ids_ok and all(abs(metric[i] - saved_metric[i]) <= TOLERANCE * saved_metric[i] for i in metric)
top10 = sorted(metric, key=metric.get, reverse=True)[:10]  # highest first
top10_ok = top10 == saved_top10

print("TOP 10 (highest first)")
for rank, sid in enumerate(top10, 1):
    print(f"\n{rank:2}. sample {sid} | score {metric[sid]:.1f} | XL {xl[sid]:.2f} | zlib bytes {size[sid]}")
    print("    " + " ".join(text[sid].split())[:150])

print(f"\nChecked: {len(metric)}")
print("zlib size:   ", "PASS" if size_ok else "FAIL")
print("zlib metric: ", "PASS" if metric_ok else "FAIL")
print("Top 10 order:", "PASS" if top10_ok else "FAIL")
