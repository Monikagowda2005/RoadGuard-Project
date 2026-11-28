
import os
import sys
import csv
import pytest
import torch

from pathlib import Path
from PIL import Image

# Locate the project root automatically
BASE = str(Path(__file__).resolve().parent.parent)

# Add project root to Python import path
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from convert import convert_box

from count_compliance import (
    load_model,
    count_riders,
    calculate_compliance,
    detect_image,
    generate_summary,
    select_worst_five,
    save_report
)

FIXTURES = os.path.join(BASE, "tests", "fixtures")

MODEL_PATH = os.path.join(
    BASE, "runs", "helmet", "train", "weights", "best.pt"
)

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# Load model once for all inference tests
@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_PATH)


# Test 1: Valid bounding box conversion
def test_valid_conversion():

    result = convert_box(
        100, 100, 20, 20, 60, 60
    )

    assert result == pytest.approx(
        (0.4, 0.4, 0.4, 0.4)
    )


# Test 2: Invalid x-coordinate order
def test_invalid_x_coordinates():

    with pytest.raises(ValueError):
        convert_box(100, 100, 60, 20, 20, 60)


# Test 3: Invalid y-coordinate order
def test_invalid_y_coordinates():

    with pytest.raises(ValueError):
        convert_box(100, 100, 20, 60, 60, 20)


# Test 4: Zero image width
def test_zero_width():

    with pytest.raises(ValueError):
        convert_box(0, 100, 20, 20, 60, 60)


# Test 5: Invalid normalized coordinates
def test_out_of_range_coordinates():

    with pytest.raises(ValueError):
        convert_box(100, 100, 20, 20, 300, 60)


# Test 6: YAML configuration
def test_yaml_configuration():

    path = os.path.join(
        BASE, "yolo_dataset/data.yaml"
    )

    with open(path) as f:
        content = f.read()

    assert "path: ./yolo_dataset" in content
    assert "train: images/train" in content
    assert "val:   images/val" in content
    assert "nc: 2" in content
    assert 'names: ["helmet", "without_helmet"]' in content


# Test 7: Model weights exist
def test_model_exists():

    assert os.path.isfile(MODEL_PATH)


# Test 8: Model loading and class mapping
def test_model_loading(model):

    assert model.names == {
        0: "helmet",
        1: "without_helmet"
    }


# Test 9: All riders wearing helmets
def test_helmet_count():

    assert count_riders([0, 0, 0]) == (3, 0)


# Test 10: Riders without helmets
def test_no_helmet_count():

    assert count_riders([1, 1, 1]) == (0, 3)


# Test 11: Mixed rider counting
def test_mixed_count():

    assert count_riders([0, 0, 0, 1]) == (3, 1)


# Test 12: Compliance calculation
def test_compliance_calculation():

    assert calculate_compliance(3, 1) == 75.0


# Test 13: Full compliance
def test_full_compliance():

    assert calculate_compliance(3, 0) == 100.0


# Test 14: No compliance
def test_no_compliance():

    assert calculate_compliance(0, 3) == 0.0


# Test 15: No riders
def test_zero_riders():

    assert count_riders([]) == (0, 0)
    assert calculate_compliance(0, 0) == 0.0


# Test 16: Fixture image verification
def test_fixture_images():

    filenames = [
        "helmet_1.png",
        "helmet_2.png",
        "helmet_3.png",
        "no_helmet_1.png",
        "no_riders.png"
    ]

    for filename in filenames:

        path = os.path.join(FIXTURES, filename)

        assert os.path.isfile(path)

        with Image.open(path) as img:
            assert img.size == (416, 416)


# Tests 17-21: Inference on all five fixtures
@pytest.mark.parametrize("filename", [
    "helmet_1.png",
    "helmet_2.png",
    "helmet_3.png",
    "no_helmet_1.png",
    "no_riders.png"
])
def test_fixture_inference(model, filename):

    path = os.path.join(FIXTURES, filename)

    counts, result = detect_image(
        model, path, DEVICE
    )

    assert result is not None

    assert counts["helmet_count"] >= 0
    assert counts["no_helmet_count"] >= 0

    assert counts["total_riders"] == (
        counts["helmet_count"] +
        counts["no_helmet_count"]
    )

    assert 0 <= counts["compliance_pct"] <= 100

    assert counts["compliance_pct"] == (
        calculate_compliance(
            counts["helmet_count"],
            counts["no_helmet_count"]
        )
    )


# Test 22: CSV report structure
def test_csv_columns():

    path = os.path.join(
        BASE, "compliance_report.csv"
    )

    with open(path) as f:

        reader = csv.DictReader(f)

        assert reader.fieldnames == [
            "filename",
            "helmet_count",
            "no_helmet_count",
            "total_riders",
            "compliance_pct"
        ]


# Test 23: CSV row count
def test_csv_row_count():

    path = os.path.join(
        BASE, "compliance_report.csv"
    )

    with open(path) as f:
        records = list(csv.DictReader(f))

    assert len(records) == 150


# Test 24: CSV data consistency
def test_csv_data_consistency():

    path = os.path.join(
        BASE, "compliance_report.csv"
    )

    with open(path) as f:

        for row in csv.DictReader(f):

            helmet = int(row["helmet_count"])
            no_helmet = int(row["no_helmet_count"])
            total = int(row["total_riders"])

            assert total == helmet + no_helmet

            assert float(row["compliance_pct"]) == (
                calculate_compliance(
                    helmet, no_helmet
                )
            )


# Test 25: Overall summary calculation
def test_summary():

    records = [
        {"helmet_count": 3, "no_helmet_count": 1},
        {"helmet_count": 1, "no_helmet_count": 1}
    ]

    summary = generate_summary(records)

    assert summary["total_images"] == 2
    assert summary["total_helmet"] == 4
    assert summary["total_no_helmet"] == 2
    assert summary["total_riders"] == 6
    assert summary["overall_compliance"] == 66.67


# Test 26: Worst five image selection
def test_worst_five():

    records = [
        {
            "filename": "a.png",
            "total_riders": 2,
            "no_helmet_count": 2,
            "compliance_pct": 0
        },
        {
            "filename": "b.png",
            "total_riders": 2,
            "no_helmet_count": 0,
            "compliance_pct": 100
        },
        {
            "filename": "c.png",
            "total_riders": 0,
            "no_helmet_count": 0,
            "compliance_pct": 0
        }
    ]

    result = select_worst_five(records)

    assert len(result) == 2
    assert result[0]["filename"] == "a.png"


# Test 27: CSV generation
def test_save_report(tmp_path):

    records = [{
        "filename": "test.png",
        "helmet_count": 3,
        "no_helmet_count": 1,
        "total_riders": 4,
        "compliance_pct": 75.0
    }]

    output = tmp_path / "test_report.csv"

    save_report(records, output)

    assert output.exists()

    with open(output) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert float(rows[0]["compliance_pct"]) == 75.0
