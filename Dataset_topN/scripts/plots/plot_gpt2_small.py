"""Plot 4: XL vs Small perplexity."""
from common import run, scatter_plot


def main():
    scatter_plot("dataset1_small_perplexity.jsonl", "perplexity", "small_metric",
                 "GPT-2 Small", "GPT-2 Small Perplexity", "4_gpt2_small.png", ylog=True)


if __name__ == "__main__":
    run(main)