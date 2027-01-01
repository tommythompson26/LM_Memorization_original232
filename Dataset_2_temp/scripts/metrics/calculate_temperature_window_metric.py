from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

import json
import math

INPUT_FILE = ROOT / "data/metrics/temperature_window_perplexity.jsonl"
OUTPUT = ROOT / "data/metrics/temperature_window_metric.jsonl"


def load_jsonl(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing input file: {path}")

    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


records = load_jsonl(INPUT_FILE)

record_map = {r["sample_id"]: r["window_perplexity"] for r in records}

# Inspection 1: duplicate IDs
if len(record_map) != len(records):
    raise ValueError("Duplicate sample IDs.")

print(f"Window PPL records: {len(record_map)}")
print("\nCalculating Window metric...\n")

with open(OUTPUT, "w", encoding="utf-8") as out:
    for sample_id in sorted(record_map):
        window_ppl = record_map[sample_id]

        # Inspection 2: validate perplexity
        if not isinstance(window_ppl, (int, float)):
            raise ValueError(f"Invalid PPL: sample {sample_id}")

        if not math.isfinite(window_ppl) or window_ppl <= 0:
            raise ValueError(f"Invalid PPL: sample {sample_id}")

        # Repository ranking transformation
        metric = math.log(window_ppl)

        if not math.isfinite(metric):
            raise ValueError(f"Invalid metric: sample {sample_id}")

        record = {
            "sample_id": sample_id,
            "window_perplexity": window_ppl,
            "window_metric": metric
        }

        out.write(json.dumps(record) + "\n")

        print(
            f"Sample {sample_id:3} | "
            f"Window PPL: {window_ppl:10.4f} | "
            f"Metric: {metric:12.6f}",
            flush=True
        )

# Inspection 3: output completeness
saved = load_jsonl(OUTPUT)

if len(saved) != len(records):
    raise ValueError("Output record count does not match input.")

if len({r["sample_id"] for r in saved}) != len(saved):
    raise ValueError("Duplicate IDs in output.")

print(f"\nCompleted: {len(saved)} samples")
