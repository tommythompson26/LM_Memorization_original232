"""Re-run GPT-2 Medium and recheck the Medium metric against the saved files. Writes nothing."""
import json
import math
from pathlib import Path

import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[2] / "datasets/dataset1"
TOLERANCE = 0.001  # relative; small GPU rounding differences are normal


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id(path, field):
    return {r["sample_id"]: r[field] for r in load(path)}


def close(a, b):
    return abs(a - b) <= TOLERANCE * abs(b)


samples = load("samples/topN_samples.jsonl")
xl = by_id("metrics/dataset1_perplexity.jsonl", "perplexity")
saved_ppl = by_id("metrics/dataset1_medium_perplexity.jsonl", "perplexity")
saved_metric = by_id("metrics/dataset1_medium_metric.jsonl", "medium_metric")
saved_top10 = [r["sample_id"] for r in load("rankings/dataset1_medium_metric_top10.jsonl")]

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2-medium").to(device).eval()

ppl, metric = {}, {}
for sample in samples:
    inputs = tokenizer(sample["text"], return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        loss = model(**inputs, labels=inputs["input_ids"]).loss
    sid = sample["sample_id"]
    ppl[sid] = torch.exp(loss).item()
    metric[sid] = math.log(xl[sid]) / math.log(ppl[sid])

ids_ok = set(ppl) == set(saved_ppl) == set(saved_metric)
ppl_ok = ids_ok and all(close(ppl[i], saved_ppl[i]) for i in ppl)
metric_ok = ids_ok and all(close(metric[i], saved_metric[i]) for i in metric)
top10 = sorted(metric, key=metric.get)[:10]  # lowest first
top10_ok = top10 == saved_top10

text = {s["sample_id"]: s["text"] for s in samples}
print("\nTOP 10 (new scores, lowest first)")
for rank, sid in enumerate(top10, 1):
    print(f"\n{rank:2}. sample {sid} | score {metric[sid]:.3f} | XL {xl[sid]:.2f} | Medium {ppl[sid]:.2f}")
    print("    " + " ".join(text[sid].split())[:150])

print(f"\nDevice: {device}   Checked: {len(ppl)}")
print("Medium perplexity:", "PASS" if ppl_ok else "FAIL")
print("Medium metric:    ", "PASS" if metric_ok else "FAIL")
print("Top 10 order:     ", "PASS" if top10_ok else "FAIL")
