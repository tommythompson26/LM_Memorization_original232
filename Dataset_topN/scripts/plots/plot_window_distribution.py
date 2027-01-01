"""Plot 2: minimum 50-token window perplexity histogram."""
from common import histogram, run, scores, top10


def main():
    values = scores("dataset1_window_perplexity.jsonl", "window_perplexity")
    top = top10("window_metric")
    edge = max(values[i] for i in top) * 1.02        # zoom shows all of the Top-10
    histogram(values, top, "Window", "2_window.png", ticks=[1, 3, 5, 7, 9],
              zoom=(1.0, edge), zoom_ticks=[1, 2, 3, 4])


if __name__ == "__main__":
    run(main)