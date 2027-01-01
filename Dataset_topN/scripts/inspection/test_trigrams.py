import json
import re
from collections import Counter
from pathlib import Path

# Input files
ranking_file = Path("datasets/dataset1/rankings/dataset1_perplexity_top10.jsonl")
samples_file = Path("datasets/dataset1/samples/topN_samples.jsonl")

# Output files
output_dir = Path("datasets/dataset1/inspection")
output_dir.mkdir(parents=True, exist_ok=True)

retained_file = output_dir / "perplexity_top5_deduplicated.jsonl"
removed_file = output_dir / "perplexity_top5_duplicates.jsonl"


# Step 1: Convert text into a word-level trigram multiset.
def get_trigrams(text):
    # Lowercase text and split words at whitespace and punctuation.
    words = re.findall(r"[^\W_]+", text.lower())

    # Generate consecutive groups of three words.
    trigrams = [
        tuple(words[i:i + 3])
        for i in range(len(words) - 2)
    ]

    # Counter preserves the multiplicity of each trigram.
    return Counter(trigrams)


# Step 2: Compare two trigram multisets.
def compare_trigrams(s1, s2):
    tri1 = get_trigrams(s1)
    tri2 = get_trigrams(s2)

    # Multiset intersection: shared trigrams, respecting multiplicity.
    common = tri1 & tri2

    overlap = sum(common.values())
    total = sum(tri1.values())

    # Apply the paper's duplicate criterion.
    is_duplicate = total > 0 and overlap >= total / 2

    return overlap, total, is_duplicate


# Step 3: Load the generated samples.
samples = {
    item["sample_id"]: item["text"]
    for item in map(json.loads, open(samples_file))
}

# Step 4: Load the top five Perplexity candidates.
with ranking_file.open() as f:
    candidates = [json.loads(line) for line in f][:5]


# Step 5: Compare candidates in rank order.
retained = []
removed = []

for candidate in candidates:
    sample_id = candidate["sample_id"]
    text = samples[sample_id]

    print(f"\nChecking ID {sample_id}, rank {candidate['rank']}")

    duplicate_of = None

    # Compare the candidate against previously retained samples.
    for previous in retained:
        previous_id = previous["sample_id"]

        overlap, total, duplicate = compare_trigrams(
            text,
            samples[previous_id]
        )

        percentage = (overlap / total * 100) if total else 0

        print(
            f"  vs ID {previous_id}: "
            f"{overlap}/{total} shared trigrams "
            f"({percentage:.2f}%)"
        )

        if duplicate:
            duplicate_of = previous_id
            break

    # Retain or remove the candidate.
    if duplicate_of is None:
        retained.append(candidate)
        print("  DECISION: KEEP")
    else:
        removed.append({
            **candidate,
            "duplicate_of": duplicate_of
        })
        print(f"  DECISION: REMOVE (duplicate of ID {duplicate_of})")


# Step 6: Save both results.
with retained_file.open("w") as f:
    for item in retained:
        f.write(json.dumps(item) + "\n")

with removed_file.open("w") as f:
    for item in removed:
        f.write(json.dumps(item) + "\n")


# Step 7: Display summary.
print("\n===== DE-DUPLICATION SUMMARY =====")
print(f"Original candidates: {len(candidates)}")
print(f"Retained samples: {len(retained)}")
print(f"Removed duplicates: {len(removed)}")
print(f"Retained file: {retained_file}")
print(f"Removed file: {removed_file}")