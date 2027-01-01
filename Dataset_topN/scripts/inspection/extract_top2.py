import json
from pathlib import Path

SAMPLES = Path("datasets/dataset1/samples/topN_samples.jsonl")
RANKINGS = Path("datasets/dataset1/rankings")
OUTPUT = Path("datasets/dataset1/inspection/top2_each_metric.jsonl")

metrics = [
    "perplexity",
    "small_metric",
    "medium_metric",
    "zlib_metric",
    "lowercase_metric",
    "window_metric",
]

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

samples = {
    x["sample_id"]: x["text"]
    for x in load_jsonl(SAMPLES)
}

results = []

for metric in metrics:
    path = RANKINGS / f"dataset1_{metric}_top10.jsonl"
    ranked = load_jsonl(path)

    for item in ranked[:2]:
        sid = item["sample_id"]
        results.append({
            "metric": metric,
            "rank": item.get("rank"),
            "sample_id": sid,
            "scores": item,
            "text": samples.get(sid, "SAMPLE NOT FOUND")
        })

with open(OUTPUT, "w") as f:
    for item in results:
        f.write(json.dumps(item) + "\n")

print(f"Metrics: {len(metrics)}")
print(f"Samples extracted: {len(results)}")
print(f"Saved: {OUTPUT}")
