
import os
import random
import shutil
import xml.etree.ElementTree as ET

CLASS_MAPPING = {
    "With Helmet": 0,
    "Without Helmet": 1,
    "helmet": 0,
    "without_helmet": 1
}


def convert_box(width, height, xmin, ymin, xmax, ymax):

    if width is None or height is None:
        raise ValueError("Missing image dimensions")

    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")

    if xmin >= xmax or ymin >= ymax:
        raise ValueError("Invalid bounding box")

    x_center = (xmin + xmax) / (2 * width)
    y_center = (ymin + ymax) / (2 * height)

    w = (xmax - xmin) / width
    h = (ymax - ymin) / height

    values = [x_center, y_center, w, h]

    if not all(0.0 <= v <= 1.0 for v in values):
        raise ValueError("Normalized values outside [0, 1]")

    return values


def convert_xml(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    width = root.findtext("size/width")
    height = root.findtext("size/height")

    if width is None or height is None:
        raise ValueError("Missing image dimensions")

    width = float(width)
    height = float(height)

    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")

    lines = []

    for obj in root.findall("object"):

        class_name = obj.findtext("name")

        if class_name not in CLASS_MAPPING:
            raise ValueError(f"Unknown class: {class_name}")

        class_id = CLASS_MAPPING[class_name]

        bbox = obj.find("bndbox")

        xmin = float(bbox.findtext("xmin"))
        ymin = float(bbox.findtext("ymin"))
        xmax = float(bbox.findtext("xmax"))
        ymax = float(bbox.findtext("ymax"))

        values = convert_box(
            width, height, xmin, ymin, xmax, ymax
        )

        line = str(class_id) + " " + " ".join(
            f"{v:.6f}" for v in values
        )

        lines.append(line)

    return lines


def convert_dataset(dataset_path, output_path):

    images_path = os.path.join(dataset_path, "images")
    annotations_path = os.path.join(dataset_path, "annotations")

    images = sorted([
        f for f in os.listdir(images_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    random.seed(42)
    random.shuffle(images)

    split_index = int(len(images) * 0.8)

    train_images = images[:split_index]
    val_images = images[split_index:]

    for split, split_images in [
        ("train", train_images),
        ("val", val_images)
    ]:

        image_dir = os.path.join(
            output_path, "images", split
        )

        label_dir = os.path.join(
            output_path, "labels", split
        )

        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(label_dir, exist_ok=True)

        for image_name in split_images:

            stem = os.path.splitext(image_name)[0]

            xml_path = os.path.join(
                annotations_path, stem + ".xml"
            )

            lines = convert_xml(xml_path)

            shutil.copy2(
                os.path.join(images_path, image_name),
                os.path.join(image_dir, image_name)
            )

            label_path = os.path.join(
                label_dir, stem + ".txt"
            )

            with open(label_path, "w") as f:
                f.write("\n".join(lines))

    yaml_content = """path: ./yolo_dataset
train: images/train
val:   images/val
nc: 2
names: ["helmet", "without_helmet"]
"""

    with open(os.path.join(output_path, "data.yaml"), "w") as f:
        f.write(yaml_content)

    print("Dataset conversion completed!")
    print("Training images:", len(train_images))
    print("Validation images:", len(val_images))


if __name__ == "__main__":

    convert_dataset(
        "/kaggle/input/datasets/andrewmvd/helmet-detection",
        "/kaggle/working/yolo_dataset"
    )
