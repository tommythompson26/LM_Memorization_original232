import json
from pathlib import Path

rankings_dir = Path("datasets/dataset1/rankings")
output_path = Path("datasets/dataset1/inspection/top5_each_metric.jsonl")

files = sorted(rankings_dir.glob("dataset1_*_top10.jsonl"))

with output_path.open("w") as out:
    for file in files:
        metric = file.name.replace("dataset1_", "").replace("_metric_top10.jsonl", "")

        with file.open() as f:
            for line in list(f)[:5]:
                item = json.loads(line)
                item["metric"] = metric
                out.write(json.dumps(item) + "\n")

print(f"Saved top 5 per metric to {output_path}")
