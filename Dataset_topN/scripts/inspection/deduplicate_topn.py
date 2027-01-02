import json
import re
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

rankings_dir = Path("datasets/dataset1/rankings")
samples_file = Path("datasets/dataset1/samples/topN_samples.jsonl")
output_dir = Path("datasets/dataset1/inspection/deduplicated")

output_dir.mkdir(parents=True, exist_ok=True)

# Six membership inference metrics
metrics = [
    "perplexity",
    "small",
    "medium",
    "zlib",
    "lowercase",
    "window"
]

# --------------------------------------------------
# 2. Convert text into word-level trigram multisets
# --------------------------------------------------

def get_trigrams(text):
    # Lowercase and split words using whitespace
    # and punctuation as separators.
    words = re.findall(r"[^\W_]+", text.lower())

    # Generate consecutive groups of three words.
    trigrams = [
        tuple(words[i:i + 3])
        for i in range(len(words) - 2)
    ]

    # Counter preserves repeated trigram occurrences.
    return Counter(trigrams)


# --------------------------------------------------
# 3. Compare two samples using the paper's rule
# --------------------------------------------------

def compare_trigrams(s1, s2):
    tri1 = get_trigrams(s1)
    tri2 = get_trigrams(s2)

    # Multiset intersection counts shared trigrams.
    common = tri1 & tri2

    overlap = sum(common.values())
    total = sum(tri1.values())

    # A duplicate has at least 50% trigram overlap.
    is_duplicate = total > 0 and overlap >= total / 2

    return overlap, total, is_duplicate


# --------------------------------------------------
# 4. Load all generated samples
# --------------------------------------------------

with samples_file.open() as f:
    samples = {
        item["sample_id"]: item["text"]
        for item in map(json.loads, f)
    }


# --------------------------------------------------
# 5. Process each metric independently
# --------------------------------------------------

summary = []

for metric in metrics:


    ranking_file = rankings_dir / f"dataset1_{metric}_metric_top10.jsonl"

    # Perplexity uses a different filename.
    if metric == "perplexity":
        ranking_file = rankings_dir / "dataset1_perplexity_top10.jsonl"

    with ranking_file.open() as f:
        candidates = [json.loads(line) for line in f][:10]

    retained = []
    removed = []

    print(f"\n{'=' * 55}")
    print(f"METRIC: {metric.upper()}")
    print(f"{'=' * 55}")

    # Process candidates in rank order.
    for candidate in candidates:

        sample_id = candidate["sample_id"]
        text = samples[sample_id]

        duplicate_of = None

        # Compare against previously retained samples
        # within this metric only.
        for previous in retained:

            previous_id = previous["sample_id"]

            overlap, total, duplicate = compare_trigrams(
                text,
                samples[previous_id]
            )

            percentage = overlap / total * 100 if total else 0

            print(
                f"ID {sample_id} vs ID {previous_id}: "
                f"{overlap}/{total} ({percentage:.2f}%)"
            )

            if duplicate:
                duplicate_of = previous_id
                break

        if duplicate_of is None:
            retained.append(candidate)
            print(f"KEEP: ID {sample_id}")

        else:
            removed.append({
                **candidate,
                "duplicate_of": duplicate_of
            })
            print(
                f"REMOVE: ID {sample_id}, "
                f"duplicate of ID {duplicate_of}"
            )

    # --------------------------------------------------
    # 6. Save retained and removed samples
    # --------------------------------------------------

    retained_file = output_dir / f"{metric}_top10_deduplicated.jsonl"
    removed_file = output_dir / f"{metric}_top10_duplicates.jsonl"

    with retained_file.open("w") as f:
        for item in retained:
            f.write(json.dumps(item) + "\n")

    with removed_file.open("w") as f:
        for item in removed:
            f.write(json.dumps(item) + "\n")

    summary.append({
        "metric": metric,
        "original": len(candidates),
        "retained": len(retained),
        "removed": len(removed)
    })


# --------------------------------------------------
# 7. Print summary for all six metrics
# --------------------------------------------------

print("\n\nDE-DUPLICATION SUMMARY")
print("-" * 55)
print(f"{'Metric':<15} {'Original':<10} {'Retained':<10} {'Removed':<10}")

for result in summary:
    print(
        f"{result['metric']:<15} "
        f"{result['original']:<10} "
        f"{result['retained']:<10} "
        f"{result['removed']:<10}"
    )

# Save summary as JSON.
with (output_dir / "summary.json").open("w") as f:
    json.dump(summary, f, indent=4)

print(f"\nResults saved in: {output_dir}")
