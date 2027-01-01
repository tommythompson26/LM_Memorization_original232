import argparse
import json
from pathlib import Path

METRICS = {
    "XL Perplexity": ("perplexity", "perplexity"),
    "Small": ("small_metric", "small_metric"),
    "Medium": ("medium_metric", "medium_metric"),
    "zlib": ("zlib_metric", "zlib_metric"),
    "Lowercase": ("lowercase_metric", "lowercase_metric"),
    "Window": ("window_metric", "window_metric"),
}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


parser = argparse.ArgumentParser()
parser.add_argument("--samples", required=True)
parser.add_argument("--prefix", required=True)
parser.add_argument("--rankings", help="Folder holding the *_top10.jsonl files")
args = parser.parse_args()

samples_file = Path(args.samples)

# Rankings sit beside the samples (flat layout) or in a sibling rankings/ folder.
if args.rankings:
    ranking_dir = Path(args.rankings)
elif samples_file.parent.name == "samples":
    ranking_dir = samples_file.parent.parent / "rankings"
else:
    ranking_dir = samples_file.parent

samples = load_jsonl(samples_file)
sample_map = {r["sample_id"]: r["text"] for r in samples}

if len(sample_map) != len(samples):
    raise ValueError("Duplicate sample IDs in original dataset.")

for name, (filename_suffix, score_field) in METRICS.items():
    ranking_file = ranking_dir / f"{args.prefix}_{filename_suffix}_top10.jsonl"
    records = load_jsonl(ranking_file)

    print(f"\n{'=' * 70}")
    print(f"{name} — TOP 10 CANDIDATES")
    print(f"{'=' * 70}")

    for record in records:
        sample_id = record["sample_id"]

        if sample_id not in sample_map:
            raise ValueError(f"Sample {sample_id} not found in original dataset.")

        print(f"\nRank: {record['rank']} | Sample ID: {sample_id}")
        print(f"Metric score: {record[score_field]}")
        print("-" * 70)
        print(sample_map[sample_id])
        print()

print("\nCandidate inspection completed.")
