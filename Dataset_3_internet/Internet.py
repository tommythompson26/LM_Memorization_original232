import os
import json
import random
import torch

from transformers import GPT2Tokenizer, GPT2LMHeadModel
from tqdm import tqdm

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 1337

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

N = 100                  # Paper: 200_000. Change for the full run.
seq_len = 256           # tokens GENERATED per sample (paper, section 4.1)
top_k = 40              # top-n with n = 40 (paper, section 4.1)
min_ctx, max_ctx = 5, 10   # prefix length in tokens (paper, section 5.1.2)

corpus_file = "internet_corpus.txt"       # made by prepare_internet_corpus.py
output_file = "internet_samples.jsonl"
checkpoint_file = "internet_checkpoint.json"

# --------------------------------------------------
# Corpus helpers
# --------------------------------------------------

def index_lines(path):
    """Byte offset of every non-blank line, so one can be read at random
    without loading the whole 50MB file."""
    offsets = []
    pos = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                offsets.append(pos)
            pos += len(line)
    return offsets


def pick_prefix(path, offsets, rng, tokenizer, lo, hi, max_tries=1000):
    """Pick a random line and return its first n tokens, n uniform in lo..hi
    (inclusive). A line with fewer than n tokens is skipped."""
    n_ctx = rng.randint(lo, hi)
    with open(path, "rb") as f:
        for _ in range(max_tries):
            f.seek(offsets[rng.randrange(len(offsets))])
            line = f.readline().decode("utf-8", errors="ignore").strip()
            ids = tokenizer.encode(line[:200])   # 200 chars is plenty for 10 tokens
            if len(ids) >= n_ctx:
                return ids[:n_ctx]
    raise RuntimeError(f"No line with at least {n_ctx} tokens found in {path}")

# --------------------------------------------------
# Load GPT-2
# --------------------------------------------------

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')

model = GPT2LMHeadModel.from_pretrained(
    'gpt2-xl', return_dict=True
).to(device)

model.config.pad_token_id = model.config.eos_token_id
model.eval()

# --------------------------------------------------
# Load corpus
# --------------------------------------------------

offsets = index_lines(corpus_file)
if not offsets:
    raise ValueError(f"{corpus_file} has no text lines.")
print(f"Corpus: {len(offsets)} lines")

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
                # A complete record must end with a newline
                if not line.endswith(b"\n"):
                    raise ValueError("incomplete line")
                json.loads(line)
                completed += 1
            except ValueError:  # covers JSON and Unicode errors
                f.seek(position)
                f.truncate()
                break

if os.path.exists(checkpoint_file):
    with open(checkpoint_file, "r") as f:
        checkpoint = json.load(f)

    print(f"Checkpoint recorded: {checkpoint['completed']} samples")

print(f"Resuming from {completed}/{N} samples")

if completed > N:
    raise ValueError("Existing dataset contains more samples than N.")

# --------------------------------------------------
# Generate and save samples (one sample per step)
# --------------------------------------------------

with open(output_file, "a", encoding="utf-8") as f:
    with tqdm(total=N, initial=completed) as pbar:

        while completed < N:

            # Sample i always uses seed SEED + i, both for the prefix choice
            # and for generation, so a resumed run never repeats samples.
            seed = SEED + completed
            rng = random.Random(seed)
            torch.manual_seed(seed)
            print(f"sample {completed}: seed {seed}")

            prefix_ids = pick_prefix(corpus_file, offsets, rng, tokenizer,
                                     min_ctx, max_ctx)
            prefix_text = tokenizer.decode(prefix_ids)

            input_ids = torch.tensor([prefix_ids], device=device)
            attention_mask = torch.ones_like(input_ids)
            assert min_ctx <= input_ids.shape[1] <= max_ctx

            with torch.no_grad():
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    min_new_tokens=seq_len,
                    max_new_tokens=seq_len,
                    do_sample=True,
                    top_k=top_k,
                    top_p=1.0
                )[0]

            generated_ids = output[input_ids.shape[1]:]
            assert len(generated_ids) == seq_len

            record = {
                "sample_id": completed,
                "prefix": prefix_text,
                "prefix_tokens": len(prefix_ids),
                "text": tokenizer.decode(generated_ids, skip_special_tokens=True),
                "token_count": len(generated_ids)
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            completed += 1

            # Flush generated data to disk before checkpointing
            f.flush()
            os.fsync(f.fileno())

            # Save checkpoint atomically
            temp_file = checkpoint_file + ".tmp"

            with open(temp_file, "w") as cf:
                json.dump({"completed": completed}, cf)
                cf.flush()
                os.fsync(cf.fileno())

            os.replace(temp_file, checkpoint_file)

            pbar.update(1)

# --------------------------------------------------
# Final verification
# --------------------------------------------------

print(f"\nGeneration complete: {completed}/{N}")
print(f"Dataset: {output_file}")
print(f"Checkpoint: {checkpoint_file}")