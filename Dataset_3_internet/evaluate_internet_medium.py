
import json
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

DATASET = "internet_samples.jsonl"
MODEL_NAME = "openai-community/gpt2-medium"
OUTPUT = "internet_medium_perplexity.jsonl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading tokenizer...", flush=True)
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

print("Loading GPT-2 Medium...", flush=True)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

print(f"Model parameters: {model.num_parameters():,}", flush=True)
print(f"Device: {device}", flush=True)

def calculate_perplexity(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)


    # # Calculate cross-entropy loss by comparing model predictions with the actual input tokens.
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["input_ids"]
        )
# Convert cross-entropy loss into perplexity using Euler's number (e).
    return torch.exp(outputs.loss).item()

with open(DATASET) as f, open(OUTPUT, "w") as out:
    for line in f:
        sample = json.loads(line)
        ppl = calculate_perplexity(sample["text"])

        print(
            f"Sample {sample['sample_id']} | "
            f"Medium PPL: {ppl:.4f}",
            flush=True
        )

        out.write(json.dumps({
            "sample_id": sample["sample_id"],
            "perplexity": ppl
        }) + "\n")

print("\nMedium evaluation complete.")
print("Model:", MODEL_NAME)
print("Samples:", sum(1 for _ in open(OUTPUT)))
print("Output:", OUTPUT)
