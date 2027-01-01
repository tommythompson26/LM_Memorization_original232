from pathlib import Path
import json
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/samples/temperature_samples.jsonl"
MODEL_NAME = "gpt2"
OUTPUT = ROOT / "data/metrics/temperature_small_perplexity.jsonl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

def calculate_perplexity(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["input_ids"]
        )

    return torch.exp(outputs.loss).item()


with open(DATASET) as f, open(OUTPUT, "w") as out:
    for line in f:
        sample = json.loads(line)
        ppl = calculate_perplexity(sample["text"])

        print(f"Sample {sample['sample_id']} | Small PPL: {ppl:.4f}", flush=True)        

        record = {
            "sample_id": sample["sample_id"],
            "perplexity": ppl
        }
        out.write(json.dumps(record) + "\n")

print("Small model perplexity evaluation complete.")
print("Model:", MODEL_NAME)
print("Device:", device)
print("Dataset:", DATASET)
