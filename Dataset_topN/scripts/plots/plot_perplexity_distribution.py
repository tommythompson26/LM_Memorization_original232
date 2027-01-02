"""Plot 1: XL perplexity histogram."""
from common import histogram, run, top10, xl_scores


def main():
    values, top = xl_scores(), top10("perplexity")
    edge = max(values[i] for i in top) * 1.02        # zoom shows all of the Top-10
    histogram(values, top, "Perplexity", "1_perplexity.png",
              ticks=[1, 3, 5, 7, 9], zoom=(1.0, edge), zoom_ticks=[1, 2, 3, 4, 5])


if __name__ == "__main__":
    run(main)