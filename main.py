# main.py
from capture import capture_daily_image
from preprocess import segment_plant_by_green
from detect import predict_pest
from export import export_result
import os

MODEL_PATH = 'models/model.tflite'
GOPRO_URL = None  # setar se usar GoPro em rede: 'http://192.168.x.x/photo.jpg'

def compute_growth(area, history_areas):
    if not history_areas:
        return 0.0
    first = history_areas[0]
    if first == 0:
        return 0.0
    return (area - first) / first * 100.0

def load_history_areas():
    # Leitura simples do CSV para ter área histórica
    import csv
    areas = []
    if os.path.exists('results.csv'):
        with open('results.csv', 'r') as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    areas.append(int(r.get('area_pixels', 0)))
                except:
                    pass
    return areas

def run_daily_job():
    img_path = capture_daily_image(gopro_url=GOPRO_URL)
    mask, area, bbox_area = segment_plant_by_green(img_path)
    history = load_history_areas()
    growth_pct = compute_growth(area, history)
    pest_result = predict_pest(img_path, MODEL_PATH)
    rec = export_result(img_path, area, bbox_area, growth_pct, pest_result)
    print('Saved record:', rec)

if __name__ == '__main__':
    run_daily_job()
