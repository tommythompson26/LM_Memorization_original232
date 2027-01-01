from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

import json
import math

XL_FILE = ROOT / "data/metrics/temperature_perplexity.jsonl"
SMALL_FILE = ROOT / "data/metrics/temperature_small_perplexity.jsonl"
OUTPUT = ROOT / "data/metrics/temperature_small_metric.jsonl"

def load_results(path):
    with open(path) as f:
        return {
            record["sample_id"]: record["perplexity"]
            for record in map(json.loads, f)
        }

xl = load_results(XL_FILE)
small = load_results(SMALL_FILE)

if xl.keys() != small.keys():
    raise ValueError("Sample IDs do not match.")

print(f"XL samples: {len(xl)}")
print(f"Small samples: {len(small)}")
print("\nCalculating Small metric...\n")

with open(OUTPUT, "w") as out:
    for sample_id in sorted(xl):
        xl_ppl = xl[sample_id]
        small_ppl = small[sample_id]

        if xl_ppl <= 0 or small_ppl <= 0 or xl_ppl == 1:
            raise ValueError(f"Invalid PPL values for sample {sample_id}")

        metric = math.log(small_ppl) / math.log(xl_ppl)

        print(
            f"Sample {sample_id:3} | "
            f"Small PPL: {small_ppl:10.4f} | "
            f"XL PPL: {xl_ppl:10.4f} | "
            f"Small metric: {metric:10.6f}",
            flush=True
        )

        out.write(json.dumps({
            "sample_id": sample_id,
            "small_metric": metric
        }) + "\n")

print(f"\nCompleted: {len(xl)} samples")
print(f"Results saved to: {OUTPUT}")
