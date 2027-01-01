import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
TOP_N = 10

METRICS = [
    ("XL Perplexity", "datasets/dataset1/metrics/dataset1_perplexity.jsonl", "perplexity", True, "dataset1_perplexity"),
    ("Small", "datasets/dataset1/metrics/dataset1_small_metric.jsonl", "small_metric", False, "dataset1_small_metric"),
    ("Medium", "datasets/dataset1/metrics/dataset1_medium_metric.jsonl", "medium_metric", True, "dataset1_medium_metric"),
    ("zlib", "datasets/dataset1/metrics/dataset1_zlib_metric.jsonl", "zlib_metric", False, "dataset1_zlib_metric"),
    ("Lowercase", "datasets/dataset1/metrics/dataset1_lowercase_metric.jsonl", "lowercase_metric", False, "dataset1_lowercase_metric"),
    ("Window", "datasets/dataset1/metrics/dataset1_window_metric.jsonl", "window_metric", True, "dataset1_window_metric"),
]

def load_jsonl(filename):
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")

    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    ids = [r["sample_id"] for r in records]

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample IDs in {filename}")

    return records


# Load and validate all six metric files
datasets = {}

for name, filename, score_field, ascending, prefix in METRICS:
    records = load_jsonl(filename)
    datasets[name] = records
    print(f"{name}: {len(records)} records")

reference_ids = {
    r["sample_id"] for r in datasets["XL Perplexity"]
}

for name, records in datasets.items():
    if {r["sample_id"] for r in records} != reference_ids:
        raise ValueError(f"Sample IDs do not match: {name}")

print("\nAll six datasets have matching sample IDs.")
print("\nRanking samples...\n")


# Rank each metric independently
for name, filename, score_field, ascending, prefix in METRICS:
    records = datasets[name]

    for record in records:
        score = record[score_field]

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError(
                f"Invalid {score_field} for sample {record['sample_id']}"
            )

    ranked = sorted(
        records,
        key=lambda r: r[score_field],
        reverse=not ascending
    )

    for rank, record in enumerate(ranked, start=1):
        record["rank"] = rank

    OUTPUT_DIR = Path("datasets/dataset1/rankings")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ranked_file = OUTPUT_DIR / f"{prefix}_pilot_ranked.jsonl"
    top_file = OUTPUT_DIR / f"{prefix}_top10.jsonl"

    with open(ranked_file, "w", encoding="utf-8") as f:
        for record in ranked:
            f.write(json.dumps(record) + "\n")

    with open(top_file, "w", encoding="utf-8") as f:
        for record in ranked[:TOP_N]:
            f.write(json.dumps(record) + "\n")

    print(
        f"{name:15} | "
        f"{'Ascending' if ascending else 'Descending':10} | "
        f"Top {TOP_N} saved"
    )

print("\nPilot ranking completed.")
print(f"Datasets: {len(METRICS)}")
print(f"Samples per ranking: {len(reference_ids)}")
print(f"Candidates selected: {len(METRICS) * TOP_N}")
