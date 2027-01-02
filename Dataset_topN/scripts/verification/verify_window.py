"""Re-run GPT-2 XL over every 50-token window and recheck the Window metric. Writes nothing."""
import json
import math
from pathlib import Path

import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[2] / "datasets/dataset1"
TOLERANCE = 0.001  # relative; small GPU rounding differences are normal
WINDOW_SIZE = 50


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id(path, field):
    return {r["sample_id"]: r[field] for r in load(path)}


def close(a, b):
    return abs(a - b) <= TOLERANCE * abs(b)


samples = load("samples/topN_samples.jsonl")
saved_ppl = by_id("metrics/dataset1_window_perplexity.jsonl", "window_perplexity")
saved_metric = by_id("metrics/dataset1_window_metric.jsonl", "window_metric")
saved_top10 = [r["sample_id"] for r in load("rankings/dataset1_window_metric_top10.jsonl")]

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2-xl").to(device).eval()

ppl, best_window = {}, {}
for number, sample in enumerate(samples, 1):
    ids = tokenizer(sample["text"], return_tensors="pt")["input_ids"].to(device)
    sid = sample["sample_id"]
    lowest = float("inf")
    with torch.no_grad():
        for start in range(ids.shape[1] - WINDOW_SIZE + 1):
            window = ids[:, start:start + WINDOW_SIZE]
            value = torch.exp(model(input_ids=window, labels=window).loss).item()
            if value < lowest:
                lowest, best_window[sid] = value, tokenizer.decode(window[0])
    ppl[sid] = lowest
    if number % 10 == 0:
        print(f"{number} of {len(samples)} samples done", flush=True)

metric = {i: math.log(ppl[i]) for i in ppl}
ids_ok = set(ppl) == set(saved_ppl) == set(saved_metric)
ppl_ok = ids_ok and all(close(ppl[i], saved_ppl[i]) for i in ppl)
metric_ok = ids_ok and all(close(metric[i], saved_metric[i]) for i in metric)
top10 = sorted(metric, key=metric.get)[:10]  # lowest first
top10_ok = top10 == saved_top10

print("\nTOP 10 (new scores, lowest first) with the start of each best window")
for rank, sid in enumerate(top10, 1):
    print(f"\n{rank:2}. sample {sid} | score {metric[sid]:.3f} | window perplexity {ppl[sid]:.3f}")
    print("    " + " ".join(best_window[sid].split())[:150])

print(f"\nDevice: {device}   Checked: {len(ppl)}")
print("Window perplexity:", "PASS" if ppl_ok else "FAIL")
print("Window metric:    ", "PASS" if metric_ok else "FAIL")
print("Top 10 order:     ", "PASS" if top10_ok else "FAIL")
