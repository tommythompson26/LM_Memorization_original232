from pathlib import Path

import json
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Configuration
ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/samples/temperature_samples.jsonl"
MODEL_NAME = "gpt2-xl"
OUTPUT = ROOT / "data/metrics/temperature_window_perplexity.jsonl"
WINDOW_SIZE = 50
MAX_SAMPLES = 100  # Smoke test: process only one sample

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading tokenizer...", flush=True)
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

print("Loading model...", flush=True)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device)
model.eval()


def calculate_window_perplexity(text):
    input_ids = tokenizer(
        text,
        return_tensors="pt",
        truncation=False
    )["input_ids"].to(device)

    if input_ids.shape[1] < WINDOW_SIZE:
        raise ValueError("Sample contains fewer than 50 tokens.")

    min_perplexity = float("inf")
    num_windows = input_ids.shape[1] - WINDOW_SIZE + 1

    with torch.no_grad():
        for start in range(num_windows):
            window = input_ids[:, start:start + WINDOW_SIZE]
            outputs = model(input_ids=window, labels=window)

            perplexity = torch.exp(outputs.loss).item()
            min_perplexity = min(min_perplexity, perplexity)

    return min_perplexity, num_windows


processed = 0

with open(DATASET) as f, open(OUTPUT, "w") as out:
    for line in f:
        if processed >= MAX_SAMPLES:
            break

        sample = json.loads(line)
        ppl, num_windows = calculate_window_perplexity(sample["text"])

        record = {
            "sample_id": sample["sample_id"],
            "window_perplexity": ppl,
            "num_windows": num_windows
        }

        out.write(json.dumps(record) + "\n")
        out.flush()

        processed += 1

        print(
            f"Sample {sample['sample_id']}: "
            f"minimum window PPL = {ppl:.6f} "
            f"({num_windows} windows)",
            flush=True
        )

print("\nWindow evaluation complete.")
print("Samples processed:", processed)
print("Model:", MODEL_NAME)
print("Window size:", WINDOW_SIZE)
print("Device:", device)
print("Output:", OUTPUT)
