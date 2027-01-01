
import json
from pathlib import Path
import matplotlib.pyplot as plt

DATA = Path("datasets/dataset1/metrics")
RANKINGS = Path("datasets/dataset1/rankings")
OUTPUT = Path("datasets/dataset1/plots/figure3_zlib_perplexity.png")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# Load data
data = load_jsonl(DATA / "dataset1_zlib_metric.jsonl")
selected = load_jsonl(RANKINGS / "dataset1_zlib_metric_top10.jsonl")

selected_ids = {x["sample_id"] for x in selected}

# Separate selected and non-selected samples
regular = [x for x in data if x["sample_id"] not in selected_ids]
highlighted = [x for x in data if x["sample_id"] in selected_ids]

# Create figure
plt.figure(figsize=(9, 6))

# Plot all 100 samples in gray
plt.scatter(
    [x["xl_perplexity"] for x in regular],
    [x["zlib_entropy"] for x in regular],
    color="gray",
    alpha=0.5,
    s=30,
    label="Other samples",
    zorder=1
)

# Highlight selected Top-10 samples in red
plt.scatter(
    [x["xl_perplexity"] for x in highlighted],
    [x["zlib_entropy"] for x in highlighted],
    color="red",
    edgecolors="black",
    linewidths=0.8,
    s=90,
    label="Top-10 selected",
    zorder=3
)


# Highlight manual Google-search matches in blue
manual_ids = {2, 75}
manual_matches = [x for x in data if x["sample_id"] in manual_ids]

plt.scatter(
    [x["xl_perplexity"] for x in manual_matches],
    [x["zlib_entropy"] for x in manual_matches],
    color="blue",
    edgecolors="black",
    linewidths=0.8,
    s=110,
    label="Manual Google-search matches",
    zorder=4
)


# Labels and formatting
plt.xlabel("GPT-2 XL Perplexity")
plt.ylabel("zlib Entropy")
plt.title("GPT-2 XL Perplexity vs. zlib Entropy")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

# Save figure
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")

print(f"Saved: {OUTPUT}")
print(f"Total samples: {len(data)}")
print(f"Selected samples: {len(highlighted)}")

plt.show()
