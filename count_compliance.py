
from ultralytics import YOLO

MODEL_PATH = "runs/helmet/train/weights/best.pt"
CONF_THRESHOLD = 0.25
IMAGE_SIZE = 416


# Load the trained model
def load_model(model_path=MODEL_PATH):
    return YOLO(model_path)


# Count riders based on predicted class IDs
def count_riders(class_ids):

    helmet_count = 0
    no_helmet_count = 0

    for class_id in class_ids:

        if int(class_id) == 0:
            helmet_count += 1

        elif int(class_id) == 1:
            no_helmet_count += 1

    return helmet_count, no_helmet_count


# Calculate helmet compliance percentage
def calculate_compliance(helmet_count, no_helmet_count):

    total_riders = helmet_count + no_helmet_count

    if total_riders == 0:
        return 0.0

    return round((helmet_count / total_riders) * 100, 2)


# Perform inference on a single image
def detect_image(model, image_path, device="cpu"):

    results = model.predict(
        source=str(image_path),
        conf=CONF_THRESHOLD,
        imgsz=IMAGE_SIZE,
        device=device,
        verbose=False
    )

    result = results[0]

    class_ids = result.boxes.cls.cpu().tolist()

    helmet_count, no_helmet_count = count_riders(class_ids)

    total_riders = helmet_count + no_helmet_count

    compliance_pct = calculate_compliance(
        helmet_count,
        no_helmet_count
    )

    return {
        "helmet_count": helmet_count,
        "no_helmet_count": no_helmet_count,
        "total_riders": total_riders,
        "compliance_pct": compliance_pct
    }, result

import os
import csv
import torch
from PIL import Image


# Process all validation images
def process_dataset(model, val_path, device="cpu"):

    records = []

    filenames = sorted([
        f for f in os.listdir(val_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    for filename in filenames:

        image_path = os.path.join(val_path, filename)

        counts, _ = detect_image(
            model, image_path, device
        )

        records.append({
            "filename": filename,
            **counts
        })

    return records


# Generate CSV report
def save_report(records, csv_path):

    fieldnames = [
        "filename",
        "helmet_count",
        "no_helmet_count",
        "total_riders",
        "compliance_pct"
    ]

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


# Generate overall summary
def generate_summary(records):

    helmet = sum(r["helmet_count"] for r in records)

    no_helmet = sum(
        r["no_helmet_count"] for r in records
    )

    return {
        "total_images": len(records),
        "total_helmet": helmet,
        "total_no_helmet": no_helmet,
        "total_riders": helmet + no_helmet,
        "overall_compliance": calculate_compliance(
            helmet, no_helmet
        )
    }


# Select worst five compliance images
def select_worst_five(records):

    valid_records = [
        r for r in records
        if r["total_riders"] > 0
    ]

    return sorted(
        valid_records,
        key=lambda r: (
            r["compliance_pct"],
            -r["no_helmet_count"],
            r["filename"]
        )
    )[:5]


# Save worst five annotated images
def save_worst_images(
    model, records, val_path,
    output_path, device="cpu"
):

    os.makedirs(output_path, exist_ok=True)

    worst_records = select_worst_five(records)

    for index, record in enumerate(
        worst_records, start=1
    ):

        image_path = os.path.join(
            val_path, record["filename"]
        )

        _, result = detect_image(
            model, image_path, device
        )

        annotated = result.plot()[:, :, ::-1]

        save_path = os.path.join(
            output_path,
            f"{index}_{record['filename']}"
        )

        Image.fromarray(annotated).save(save_path)


# Main execution
def main():

    device = 0 if torch.cuda.is_available() else "cpu"

    val_path = "yolo_dataset/images/val"

    model = load_model()

    records = process_dataset(
        model, val_path, device
    )

    save_report(records, "compliance_report.csv")

    summary = generate_summary(records)

    print("\nROADGUARD - COMPLIANCE SUMMARY")
    print("-" * 45)

    for key, value in summary.items():
        print(f"{key}: {value}")

    save_worst_images(
        model,
        records,
        val_path,
        "worst_5",
        device
    )

    print("\nCompliance report generated successfully!")
    print("Worst five images saved successfully!")


if __name__ == "__main__":
    main()
    
