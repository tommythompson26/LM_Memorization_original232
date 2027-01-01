from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

import json
import math
import zlib

SAMPLES_FILE = ROOT / "data/samples/temperature_samples.jsonl"
XL_FILE = ROOT / "data/metrics/temperature_perplexity.jsonl"
OUTPUT = ROOT / "data/metrics/temperature_zlib_metric.jsonl"


def load_jsonl(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing input file: {path}")

    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


samples = load_jsonl(SAMPLES_FILE)
xl_records = load_jsonl(XL_FILE)

sample_map = {r["sample_id"]: r["text"] for r in samples}
xl_map = {r["sample_id"]: r["perplexity"] for r in xl_records}

# Inspection 1: duplicate IDs
if len(sample_map) != len(samples):
    raise ValueError("Duplicate sample IDs in samples file.")

if len(xl_map) != len(xl_records):
    raise ValueError("Duplicate sample IDs in XL file.")

# Inspection 2: matching sample IDs
if sample_map.keys() != xl_map.keys():
    raise ValueError("Sample IDs do not match.")

print(f"Samples loaded: {len(sample_map)}")
print(f"XL PPL records: {len(xl_map)}")
print("\nCalculating zlib metric...\n")

results = []

with open(OUTPUT, "w", encoding="utf-8") as out:
    for sample_id in sorted(sample_map):
        text = sample_map[sample_id]
        xl_ppl = xl_map[sample_id]

        # Inspection 3: validate text
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty or invalid text: sample {sample_id}")

        # Inspection 4: validate perplexity
        if not math.isfinite(xl_ppl) or xl_ppl <= 0 or xl_ppl == 1:
            raise ValueError(f"Invalid XL PPL: sample {sample_id}")

        # Original repository implementation
        zlib_entropy = len(zlib.compress(text.encode("utf-8")))
        metric = zlib_entropy / math.log(xl_ppl)

        if not math.isfinite(metric):
            raise ValueError(f"Invalid zlib metric: sample {sample_id}")

        record = {
            "sample_id": sample_id,
            "zlib_entropy": zlib_entropy,
            "xl_perplexity": xl_ppl,
            "zlib_metric": metric
        }

        results.append(record)
        out.write(json.dumps(record) + "\n")

        print(
            f"Sample {sample_id:3} | "
            f"Zlib bytes: {zlib_entropy:6} | "
            f"XL PPL: {xl_ppl:10.4f} | "
            f"Zlib metric: {metric:12.6f}",
            flush=True
        )

# Inspection 5: output completeness
saved = load_jsonl(OUTPUT)

if len(saved) != len(sample_map):
    raise ValueError("Output record count does not match input.")

if len({r["sample_id"] for r in saved}) != len(saved):
    raise ValueError("Duplicate IDs in output.")

print(f"\nCompleted: {len(saved)} samples")
print(f"Results saved to: {OUTPUT}")
