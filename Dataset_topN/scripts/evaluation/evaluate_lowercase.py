import json
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Configuration
DATASET = "datasets/dataset1/samples/topN_samples.jsonl"
MODEL_NAME = "gpt2-xl"
OUTPUT = "datasets/dataset1/metrics/dataset1_lowercase_perplexity.jsonl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Load model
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


# Convert average cross-entropy loss (negative log-likelihood) into perplexity.
# exp() reverses the natural logarithm; item() returns a Python scalar.
    return torch.exp(outputs.loss).item()



with open(DATASET) as f, open(OUTPUT, "w") as out:
    for line in f:
        sample = json.loads(line)

        ppl = calculate_perplexity(sample["text"].lower())

        print(f"Sample {sample['sample_id']} | Lowercase PPL: {ppl:.4f}", flush=True)



        record = {
            "sample_id": sample["sample_id"],
            "perplexity": ppl
        }

        out.write(json.dumps(record) + "\n")

print("Perplexity evaluation complete.")

print("Model:", MODEL_NAME)
print("Device:", device)
print("Dataset:", DATASET)
