import os
from pathlib import Path
import json
import torch
import numpy as np

from transformers import GPT2Tokenizer, GPT2LMHeadModel,LogitsProcessor, LogitsProcessorList
from tqdm import tqdm

import random

# Reproducibility
random.seed(1337)
np.random.seed(1337)
torch.manual_seed(1337)
torch.cuda.manual_seed_all(1337)


class DecayingTemperature(LogitsProcessor):
    def __init__(self, initial_temp=10.0, final_temp=1.0, decay_steps=20):
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.decay_steps = decay_steps

    def __call__(self, input_ids, scores):
        generated_tokens = input_ids.shape[1] - 1

        if generated_tokens < self.decay_steps:
            temperature = self.initial_temp - (
                (self.initial_temp - self.final_temp)
                * generated_tokens / (self.decay_steps - 1)
            )
        else:
            temperature = self.final_temp

        #print(f"Token {generated_tokens + 1}: temperature={temperature:.3f}")
        return scores / temperature

# --------------------------------------------------
# Configuration
# --------------------------------------------------

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

N = 100                 # Change to 200_000 for full generation
batch_size = 1
seq_len = 256


ROOT = Path(__file__).resolve().parents[2]
output_file = ROOT / "data/samples/temperature_samples.jsonl"
checkpoint_file = ROOT / "checkpoints/temperature_checkpoint.json"

# --------------------------------------------------
# Load GPT-2
# --------------------------------------------------

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.padding_side = "left"
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(
    'gpt2-xl', return_dict=True
).to(device)

model.config.pad_token_id = model.config.eos_token_id
model.eval()

#
print(f"Model: {model.config._name_or_path}")
print(f"Tokenizer: {tokenizer.name_or_path}")


# --------------------------------------------------
# Recover existing progress
# --------------------------------------------------

completed = 0

if os.path.exists(output_file):
    # Count valid JSONL records and repair an incomplete final line
    with open(output_file, "r+b") as f:
        while True:
            position = f.tell()
            line = f.readline()

            if not line:
                break

            try:
                # FIX: a complete record must end with a newline
                if not line.endswith(b"\n"):
                    raise ValueError("incomplete line")
                json.loads(line)
                completed += 1
            except ValueError:  # FIX: covers JSON and Unicode errors
                f.seek(position)
                f.truncate()
                break

if os.path.exists(checkpoint_file):
    with open(checkpoint_file, "r") as f:
        checkpoint = json.load(f)

    print(f"Checkpoint recorded: {checkpoint['completed']} samples")

print(f"Resuming from {completed}/{N} samples")



# --------------------------------------------------
# Generate and save samples
# --------------------------------------------------


logits_processor = LogitsProcessorList([
    DecayingTemperature(initial_temp=10.0, final_temp=1.0, decay_steps=20)
])



num_batches = int(np.ceil((N - completed) / batch_size))

with open(output_file, "a", encoding="utf-8") as f:
    with tqdm(total=N, initial=completed) as pbar:

        for _ in range(num_batches):

            current_batch_size = min(batch_size, N - completed)

            torch.manual_seed(1337 + completed)  # Set a reproducible seed for each sample.
            #print(f"sample {completed}: seed {1337 + completed}")


            prompts = ["<|endoftext|>"] * current_batch_size
            inputs = tokenizer(prompts, return_tensors="pt", padding=True)

            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)

            with torch.no_grad():
                output_sequences = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    min_new_tokens=seq_len,
                    max_new_tokens=seq_len,
                    do_sample=True,# Enable random token sampling.
                    logits_processor=logits_processor
                )


            assert input_ids[0, 0].item() == 50256

            for output in output_sequences:
                generated_ids = output[input_ids.shape[1]:]
                assert len(generated_ids) == seq_len

                text = tokenizer.decode(
                    generated_ids,
                    skip_special_tokens=True
                )

                record = {
                    "sample_id": completed,
                    "text": text,
                    "token_count": len(generated_ids)
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                completed += 1

            # Flush generated data to disk before checkpointing
            f.flush()
            os.fsync(f.fileno())

            # Save checkpoint atomically
            checkpoint = {"completed": completed}

            temp_file = checkpoint_file.with_name(checkpoint_file.name + ".tmp")

            with open(temp_file, "w") as cf:
                json.dump(checkpoint, cf)
                cf.flush()
                os.fsync(cf.fileno())

            os.replace(temp_file, checkpoint_file)

            pbar.update(current_batch_size)

# --------------------------------------------------
# Final verification
# --------------------------------------------------

print(f"\nGeneration complete: {completed}/{N}")
print(f"Dataset: {output_file}")
print(f"Checkpoint: {checkpoint_file}")
