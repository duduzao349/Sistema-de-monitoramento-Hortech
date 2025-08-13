# export.py
import csv
import json
import os
from datetime import datetime

OUT_CSV = 'results.csv'
OUT_JSON = 'results.json'

FIELDNAMES = ['date','image_path','area_pixels','bbox_area','growth_pct','pest_label','pest_prob','inference_time_s']

def append_csv(record: dict):
    new_file = not os.path.exists(OUT_CSV)
    with open(OUT_CSV, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            writer.writeheader()
        writer.writerow(record)

def append_json(record: dict):
    data = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, 'r') as f:
            try:
                data = json.load(f)
            except Exception:
                data = []
    data.append(record)
    with open(OUT_JSON, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def export_result(image_path, area, bbox_area, growth_pct, pest_result):
    rec = {
        'date': datetime.now().isoformat(),
        'image_path': image_path,
        'area_pixels': area,
        'bbox_area': bbox_area,
        'growth_pct': growth_pct,
        'pest_label': pest_result['label'],
        'pest_prob': pest_result['prob_pest'],
        'inference_time_s': pest_result.get('inference_time_s', None)
    }
    append_csv(rec)
    append_json(rec)
    return rec
