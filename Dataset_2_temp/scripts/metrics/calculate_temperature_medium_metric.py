from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

import json
import math

XL_FILE = ROOT / "data/metrics/temperature_perplexity.jsonl"
MEDIUM_FILE = ROOT / "data/metrics/temperature_medium_perplexity.jsonl"
OUTPUT = ROOT / "data/metrics/temperature_medium_metric.jsonl"

def load_results(path):
    with open(path) as f:
        return {
            record["sample_id"]: record["perplexity"]
            for record in map(json.loads, f)
        }

xl = load_results(XL_FILE)
medium = load_results(MEDIUM_FILE)

if xl.keys() != medium.keys():
    raise ValueError("Sample IDs do not match.")

print(f"XL samples: {len(xl)}")
print(f"Medium samples: {len(medium)}")
print("\nCalculating Medium metric...\n")

with open(OUTPUT, "w") as out:
    for sample_id in sorted(xl):
        xl_ppl = xl[sample_id]
        medium_ppl = medium[sample_id]

        if xl_ppl <= 0 or medium_ppl <= 0 or medium_ppl == 1:
            raise ValueError(f"Invalid PPL values for sample {sample_id}")

        metric = math.log(xl_ppl) / math.log(medium_ppl)

        print(
            f"Sample {sample_id:3} | "
            f"XL PPL: {xl_ppl:10.4f} | "
            f"Medium PPL: {medium_ppl:10.4f} | "
            f"Medium metric: {metric:10.6f}",
            flush=True
        )

        out.write(json.dumps({
            "sample_id": sample_id,
            "medium_metric": metric
        }) + "\n")

print(f"\nCompleted: {len(xl)} samples")
print(f"Results saved to: {OUTPUT}")
