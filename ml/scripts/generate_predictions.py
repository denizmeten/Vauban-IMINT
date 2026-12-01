"""
Run vauban_detect_v3 on MAR20 test images and save predictions to eval/vision_predictions.csv.
Output columns: image, predicted_class, confidence, inference_time_ms
"""
import csv
import time
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT / "ml" / "models" / "vauban_detect_v3.pt"
TEST_DIR = ROOT / "ml" / "datasets" / "mar20_yolo" / "images" / "test"
OUT_DIR = ROOT / "eval"
OUT_FILE = OUT_DIR / "vision_predictions.csv"

def main():
    OUT_DIR.mkdir(exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    images = sorted(TEST_DIR.glob("*.jpg"))
    print(f"Running inference on {len(images)} test images...")

    rows = []
    for img_path in images:
        t0 = time.perf_counter()
        results = model(str(img_path), conf=0.25, imgsz=1280, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes[i].cls[0])
                conf = float(boxes[i].conf[0])
                class_name = model.names.get(cls_id, str(cls_id))
                rows.append({
                    "image": img_path.name,
                    "predicted_class": class_name,
                    "confidence": round(conf, 4),
                    "inference_time_ms": round(elapsed_ms, 1),
                })

    with open(OUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "predicted_class", "confidence", "inference_time_ms"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} predictions to {OUT_FILE}")

if __name__ == "__main__":
    main()
