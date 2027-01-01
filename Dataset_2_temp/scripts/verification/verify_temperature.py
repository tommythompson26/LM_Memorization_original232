import os
import json
import requests
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
RANKINGS = ROOT / "data/rankings"
SAMPLES = ROOT / "data/samples/temperature_samples.jsonl"
OUTPUT = ROOT / "data/verification/temperature_search_results.jsonl"

API_KEY = os.getenv("GOOGLE_API_KEY")
CX = os.getenv("GOOGLE_CSE_ID")

if not API_KEY or not CX:
    raise SystemExit(
        "Set GOOGLE_API_KEY and GOOGLE_CSE_ID before running."
    )

ranking_files = sorted(RANKINGS.glob("temperature_*_top10.jsonl"))
selected = defaultdict(list)

for path in ranking_files:
    metric = path.stem.replace("temperature_", "").replace("_top10", "")
    with path.open() as f:
        for line in list(f)[:2]:
            row = json.loads(line)
            selected[row["sample_id"]].append(metric)

samples = {}
with SAMPLES.open() as f:
    for line in f:
        row = json.loads(line)
        sid = row["sample_id"]
        if sid in selected:
            samples[sid] = row["text"]

def excerpts(text):
    words = text.split()
    if len(words) < 12:
        return [" ".join(words)]
    # Search distinctive phrases from the beginning and middle.
    start = " ".join(words[:12])
    middle_index = max(0, len(words) // 2 - 6)
    middle = " ".join(words[middle_index:middle_index + 12])
    return list(dict.fromkeys([start, middle]))

def safe_error(exc):
    """Describe an error without the request URL, which contains the API key."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    name = type(exc).__name__
    return f"{name} (HTTP {status})" if status is not None else name


def google_search(phrase):
    response = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={
            "key": API_KEY,
            "cx": CX,
            "q": f'"{phrase}"',
            "num": 10,
        },
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": item.get("snippet", ""),
        }
        for item in data.get("items", [])
    ]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w") as out:
    for sid, text in sorted(samples.items()):
        for phrase in excerpts(text):
            try:
                results = google_search(phrase)
                record = {
                    "sample_id": sid,
                    "metrics": selected[sid],
                    "query": phrase,
                    "status": "results_found" if results else "no_results",
                    "results": results,
                }
            except Exception as exc:
                record = {
                    "sample_id": sid,
                    "metrics": selected[sid],
                    "query": phrase,
                    "status": "search_error",
                    "error": safe_error(exc),
                    "results": [],
                }

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Sample {sid}: {record['status']}")

print(f"\nSaved results to: {OUTPUT}")
