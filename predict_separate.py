
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = Path("runs/helmet/train/weights/best.pt")
IMAGE_DIR = Path(r"C:\Users\monik\Downloads\RoadGuard-YOLO\RoadGuard-YOLO\helmet-detection\images")
OUTPUT_DIR = Path("predicted")

HELMET = 0
WITHOUT_HELMET = 1
CONFIDENCE = 0.25


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Images not found: {IMAGE_DIR}")

    helmet_dir = OUTPUT_DIR / "helmet"
    without_helmet_dir = OUTPUT_DIR / "without_helmet"

    helmet_dir.mkdir(parents=True, exist_ok=True)
    without_helmet_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    print("Model classes:", model.names)

    image_files = [
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    helmet_count = 0
    without_helmet_count = 0

    for image_path in sorted(image_files):
        results = model.predict(
            source=str(image_path),
            conf=CONFIDENCE,
            verbose=False
        )

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            print(image_path.name, "No detections")
            continue

        detected_classes = result.boxes.cls.int().tolist()

        print(image_path.name, "Detected classes:", detected_classes)

        if HELMET in detected_classes:
            result.save(filename=str(helmet_dir / image_path.name))
            helmet_count += 1

        if WITHOUT_HELMET in detected_classes:
            result.save(filename=str(without_helmet_dir / image_path.name))
            without_helmet_count += 1

    print("\nPrediction completed!")
    print("Images processed:", len(image_files))
    print("Images with helmet detections:", helmet_count)
    print("Images with without-helmet detections:", without_helmet_count)
    print("Results saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
