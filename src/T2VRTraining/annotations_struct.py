from config import config
import json

with open(config["dataset_path_to_annotations"], encoding="utf-8") as f:
    annotations = json.load(f)

if isinstance(annotations, dict):
    print("Top-level keys:", list(annotations))
    for key, value in annotations.items():
        print(key, type(value).__name__)
        if isinstance(value, list):
            print("First entry:", value[:1])
else:
    print("Top-level type:", type(annotations).__name__)
    print("First entry:", annotations[:1])
