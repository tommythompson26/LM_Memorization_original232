"""Compare Top-10 lists: paper wording vs repository code. Reads saved scores, writes nothing."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "datasets/dataset1/metrics"


def by_id(name, field):
    with open(ROOT / f"dataset1_{name}.jsonl", encoding="utf-8") as f:
        return {r["sample_id"]: r[field] for r in map(json.loads, f)}


xl = by_id("perplexity", "perplexity")
small = by_id("small_perplexity", "perplexity")
lower = by_id("lowercase_perplexity", "perplexity")
size = by_id("zlib_metric", "zlib_entropy")


def top10(score, highest_first):
    return sorted(xl, key=score, reverse=highest_first)[:10]


# name, repository (highest first), paper wording as we read it (lowest first)
METRICS = [
    ("Small",
     lambda i: math.log(small[i]) / math.log(xl[i]),
     lambda i: math.log(xl[i]) / math.log(small[i])),
    ("zlib",
     lambda i: size[i] / math.log(xl[i]),
     lambda i: math.log(xl[i]) / size[i]),
    ("Lowercase",
     lambda i: math.log(lower[i]) / math.log(xl[i]),
     lambda i: xl[i] / lower[i]),
]

for name, repo_score, paper_score in METRICS:
    repo, paper = top10(repo_score, True), top10(paper_score, False)
    print(f"\n{name}\nrank | repo sample | paper sample")
    for rank, (r, p) in enumerate(zip(repo, paper), 1):
        print(f"{rank:4} | {r:11} | {p:12}")
    print(f"Shared in top 10: {len(set(repo) & set(paper))} of 10   Same order: {repo == paper}")
    if set(repo) != set(paper):
        print("Only repo: ", sorted(set(repo) - set(paper)))
        print("Only paper:", sorted(set(paper) - set(repo)))
