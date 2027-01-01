"""Recompute GPT-2 XL perplexity and compare it with the saved file. Writes nothing."""
import json
from pathlib import Path

import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[2] / "datasets/dataset1"
TOLERANCE = 0.001  # relative; small GPU rounding differences are normal


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


samples = load("samples/topN_samples.jsonl")
saved = {r["sample_id"]: r["perplexity"] for r in load("metrics/dataset1_perplexity.jsonl")}

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2-xl").to(device).eval()

results = {}
for sample in samples:
    inputs = tokenizer(sample["text"], return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        loss = model(**inputs, labels=inputs["input_ids"]).loss
    sid = sample["sample_id"]
    results[sid] = torch.exp(loss).item()
    print(f"sample {sid:3} | new {results[sid]:10.4f} | saved {saved[sid]:10.4f}", flush=True)

bad = [i for i in results if abs(results[i] - saved[i]) > TOLERANCE * saved[i]]
ordered = sorted(results.values())
print(f"\nDevice: {device}")
print(f"Checked: {len(results)}   Saved: {len(saved)}")
print(f"Lowest / middle / highest: {ordered[0]:.3f} / {ordered[len(ordered) // 2]:.3f} / {ordered[-1]:.3f}")
print("PASS: all scores match" if not bad and set(results) == set(saved) else f"FAIL: differences in samples {bad}")
