"""Plot 3: XL perplexity vs zlib entropy."""
from common import run, scatter_plot


def main():
    scatter_plot("dataset1_zlib_metric.jsonl", "zlib_entropy", "zlib_metric",
                 "zlib", "zlib Entropy", "3_zlib.png", ylog=False)


if __name__ == "__main__":
    run(main)