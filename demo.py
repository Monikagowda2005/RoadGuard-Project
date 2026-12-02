from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog, messagebox
from pathlib import Path

# ==================================================
# 1. LOAD TRAINED MODEL
# ==================================================

model_path = (
    Path(__file__).resolve().parent
    / "runs/helmet/train/weights/best.pt"
)

if not model_path.exists():
    print("Error: Trained model best.pt not found.")
    exit()

model = YOLO(str(model_path))

print("RoadGuard model loaded successfully.")

# ==================================================
# 2. DETECTION CONFIGURATION
# ==================================================

CONFIDENCE = 0.10
IMAGE_SIZE = 640
IOU_THRESHOLD = 0.70

# Create file selection window
root = Tk()
root.withdraw()

# ==================================================
# 3. SELECT AND PROCESS IMAGES
# ==================================================

while True:

    image_path = filedialog.askopenfilename(
        title="RoadGuard - Select a Road Image",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png"),
            ("All files", "*.*")
        ]
    )

    if not image_path:
        print("No image selected. Exiting RoadGuard.")
        break

    # Read input image
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        messagebox.showerror(
            "Image Error",
            f"Unable to open image: {e}"
        )
        continue

    # ==================================================
    # 4. PERFORM HELMET DETECTION
    # ==================================================

    print("\nDetecting helmets...")

    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        iou=IOU_THRESHOLD,
        augment=True,
        verbose=False
    )

    output = image.copy()
    draw = ImageDraw.Draw(output)

    helmet_count = 0
    no_helmet_count = 0

    # Configure label font
    font_size = max(14, int(image.width * 0.022))

    try:
        font = ImageFont.truetype(
            "arial.ttf", font_size
        )
    except OSError:
        font = ImageFont.load_default()

    box_width = max(3, int(image.width * 0.004))

    # ==================================================
    # 5. PROCESS DETECTED BOUNDING BOXES
    # ==================================================

    for box in results[0].boxes:

        cls = int(box.cls.item())
        confidence = float(box.conf.item())

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        # Helmet class
        if cls == 0:

            helmet_count += 1
            color = (0, 180, 0)
            label = "Helmet"

        # Without helmet class
        elif cls == 1:

            no_helmet_count += 1
            color = (255, 0, 0)
            label = "Without Helmet"

        else:
            continue

        # Draw bounding box
        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=box_width
        )

        # Create confidence label
        text = f"{label} {confidence:.0%}"

        text_box = draw.textbbox(
            (0, 0),
            text,
            font=font
        )

        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]

        label_x = max(
            0,
            min(x1, image.width - text_width - 8)
        )

        label_y = max(
            0, y1 - text_height - 10
        )

        # Draw label background
        draw.rectangle(
            [
                label_x,
                label_y,
                label_x + text_width + 8,
                label_y + text_height + 8
            ],
            fill=color
        )

        # Draw label text
        draw.text(
            (
                label_x + 4 - text_box[0],
                label_y + 4 - text_box[1]
            ),
            text,
            fill="white",
            font=font
        )

    # ==================================================
    # 6. CALCULATE HELMET COMPLIANCE
    # ==================================================

    total = helmet_count + no_helmet_count

    compliance = (
        helmet_count / total * 100
        if total > 0 else 0
    )

    # ==================================================
    # 7. DISPLAY RESULTS IN TERMINAL
    # ==================================================

    print("\n====================================")
    print("         ROADGUARD RESULTS")
    print("====================================")
    print("Image:", Path(image_path).name)
    print("With Helmet:", helmet_count)
    print("Without Helmet:", no_helmet_count)
    print("Total Detections:", total)
    print(f"Helmet Compliance: {compliance:.2f}%")
    print("====================================")

    # Determine compliance status
    if total == 0:

        status = "No helmet-related instances detected"
        status_color = "gray"

    elif no_helmet_count > 0:

        status = "WARNING: Helmet violation detected!"
        status_color = "red"

    else:

        status = "All detected instances are compliant"
        status_color = "green"

    print(status)

    # ==================================================
    # 8. CREATE OUTPUT INTERFACE
    # ==================================================

    fig = plt.figure(figsize=(15, 8))

    fig.canvas.manager.set_window_title(
        "RoadGuard - Helmet Detection System"
    )

    # Original image
    plt.subplot(1, 2, 1)

    plt.imshow(image)

    plt.title(
        "Original Image",
        fontsize=14,
        fontweight="bold"
    )

    plt.axis("off")

    # Detection output
    plt.subplot(1, 2, 2)

    plt.imshow(output)

    plt.title(
        "Helmet Detection Output",
        fontsize=14,
        fontweight="bold"
    )

    plt.axis("off")

    # Main heading
    plt.suptitle(
        "ROADGUARD\n"
        "AI-Based Helmet Compliance Detection System",
        fontsize=18,
        fontweight="bold",
        color="navy"
    )

    # Helmet count
    fig.text(
        0.15, 0.13,
        f"With Helmet: {helmet_count}",
        fontsize=13,
        color="green",
        fontweight="bold"
    )

    # Without helmet count
    fig.text(
        0.35, 0.13,
        f"Without Helmet: {no_helmet_count}",
        fontsize=13,
        color="red",
        fontweight="bold"
    )

    # Total detections
    fig.text(
        0.60, 0.13,
        f"Total: {total}",
        fontsize=13,
        fontweight="bold"
    )

    # Compliance percentage
    fig.text(
        0.75, 0.13,
        f"Compliance: {compliance:.2f}%",
        fontsize=13,
        color="navy",
        fontweight="bold"
    )

    # Violation warning
    fig.text(
        0.5, 0.07,
        status,
        ha="center",
        fontsize=14,
        color=status_color,
        fontweight="bold"
    )

    # Important note
    fig.text(
        0.5, 0.025,
        "Compliance is estimated from model predictions.",
        ha="center",
        fontsize=10,
        color="gray"
    )

    plt.subplots_adjust(
        top=0.85,
        bottom=0.20,
        wspace=0.05
    )

    plt.show()
    plt.close(fig)

    # ==================================================
    # 9. PROCESS ANOTHER IMAGE
    # ==================================================

    again = messagebox.askyesno(
        "RoadGuard",
        "Do you want to detect helmets in another image?"
    )

    if not again:

        print("RoadGuard demo completed.")
        break

root.destroy()
