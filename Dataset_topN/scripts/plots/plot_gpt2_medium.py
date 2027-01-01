"""Plot 5: XL vs Medium perplexity."""
from common import run, scatter_plot


def main():
    scatter_plot("dataset1_medium_perplexity.jsonl", "perplexity", "medium_metric",
                 "GPT-2 Medium", "GPT-2 Medium Perplexity", "5_gpt2_medium.png", ylog=True)


if __name__ == "__main__":
    run(main)