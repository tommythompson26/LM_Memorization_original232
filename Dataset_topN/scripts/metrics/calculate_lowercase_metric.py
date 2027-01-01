import json
import math
from pathlib import Path

ORIGINAL_FILE = "datasets/dataset1/metrics/dataset1_perplexity.jsonl"
LOWER_FILE = "datasets/dataset1/metrics/dataset1_lowercase_perplexity.jsonl"
OUTPUT = "datasets/dataset1/metrics/dataset1_lowercase_metric.jsonl"


def load_jsonl(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing input file: {path}")

    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


original_records = load_jsonl(ORIGINAL_FILE)
lower_records = load_jsonl(LOWER_FILE)

original_map = {r["sample_id"]: r["perplexity"] for r in original_records}
lower_map = {r["sample_id"]: r["perplexity"] for r in lower_records}

# Inspection 1: duplicate IDs
if len(original_map) != len(original_records):
    raise ValueError("Duplicate IDs in original PPL file.")

if len(lower_map) != len(lower_records):
    raise ValueError("Duplicate IDs in lowercase PPL file.")

# Inspection 2: matching sample IDs
if original_map.keys() != lower_map.keys():
    raise ValueError("Sample IDs do not match.")

print(f"Original PPL records: {len(original_map)}")
print(f"Lowercase PPL records: {len(lower_map)}")
print("\nCalculating lowercase metric...\n")

with open(OUTPUT, "w", encoding="utf-8") as out:
    for sample_id in sorted(original_map):
        original_ppl = original_map[sample_id]
        lower_ppl = lower_map[sample_id]

        # Inspection 3: validate perplexities
        for name, ppl in [
            ("Original", original_ppl),
            ("Lowercase", lower_ppl)
        ]:
            if not isinstance(ppl, (int, float)) or not math.isfinite(ppl):
                raise ValueError(f"Invalid {name} PPL: sample {sample_id}")

            if ppl <= 0 or ppl == 1:
                raise ValueError(f"Invalid {name} PPL: sample {sample_id}")

        # Original repository implementation
        metric = math.log(lower_ppl) / math.log(original_ppl)

        if not math.isfinite(metric):
            raise ValueError(f"Invalid metric: sample {sample_id}")

        record = {
            "sample_id": sample_id,
            "original_perplexity": original_ppl,
            "lowercase_perplexity": lower_ppl,
            "lowercase_metric": metric
        }

        out.write(json.dumps(record) + "\n")

        print(
            f"Sample {sample_id:3} | "
            f"Original PPL: {original_ppl:10.4f} | "
            f"Lowercase PPL: {lower_ppl:10.4f} | "
            f"Metric: {metric:12.6f}",
            flush=True
        )

# Inspection 4: output completeness
saved = load_jsonl(OUTPUT)

if len(saved) != len(original_map):
    raise ValueError("Output record count does not match input.")

if len({r["sample_id"] for r in saved}) != len(saved):
    raise ValueError("Duplicate IDs in output.")

print(f"\nCompleted: {len(saved)} samples")
print(f"Results saved to: {OUTPUT}")