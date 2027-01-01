"""Plot 1: XL perplexity histogram."""
from common import histogram, run, top10, xl_scores


def main():
    histogram(xl_scores(), top10("perplexity"), "Perplexity", "1_perplexity.png",
              ticks=[1, 3, 5, 7, 9], zoom=(1.0, 2.9), zoom_ticks=[1, 2])


if __name__ == "__main__":
    run(main)