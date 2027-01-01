"""Run all six plots. One failing plot does not stop the others."""
import subprocess
import sys
from pathlib import Path

NAMES = ["perplexity_distribution", "window_distribution", "zlib",
         "gpt2_small", "gpt2_medium", "lowercase"]
done = []
for name in NAMES:
    print(f"\n== {name}", flush=True)
    result = subprocess.run([sys.executable, str(Path(__file__).parent / f"plot_{name}.py")])
    done.append((name, result.returncode == 0))
print("\nSummary")
for name, ok in done:
    print(f"  {name:25s}{'OK' if ok else 'NOT PLOTTED'}")