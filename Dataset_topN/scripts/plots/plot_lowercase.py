"""Plot 6: XL vs lowercased-text perplexity."""
from common import run, scatter_plot


def main():
    scatter_plot("dataset1_lowercase_perplexity.jsonl", "perplexity", "lowercase_metric",
                 "Lowercase", "Lowercase Perplexity", "6_lowercase.png", ylog=True)


if __name__ == "__main__":
    run(main)