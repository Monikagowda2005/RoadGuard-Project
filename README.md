# RoadGuard – Helmet Compliance Detection System

## 1. Project Overview

RoadGuard is an AI-based helmet detection and compliance monitoring system developed using YOLOv8n. It detects riders wearing helmets and riders without helmets, calculates helmet compliance percentages, and generates structured reports.

The project is developed in three chapters, covering data exploration, model training and evaluation, and helmet compliance reporting with automated testing.

## 2. Project Objectives

- Detect helmet and without-helmet instances.
- Explore and visualize the helmet detection dataset.
- Convert PASCAL VOC annotations into YOLO format.
- Fine-tune a pretrained YOLOv8n model.
- Evaluate model performance using precision, recall and mAP50.
- Calculate helmet compliance percentages.
- Generate CSV reports and annotated images.
- Validate the pipeline using automated tests.

## 3. Dataset

**Dataset:** [Helmet Detection Dataset – Kaggle](https://www.kaggle.com/datasets/andrewmvd/helmet-detection)

The project uses the Helmet Detection dataset containing images and PASCAL VOC XML annotations.

### Dataset Summary

| Parameter | Count |
|---|---:|
| Original images | 764 |
| Original annotations | 1,451 |
| Excluded images due to invalid annotations | 15 |
| Cleaned dataset | 749 |
| Training images | 599 |
| Validation images | 150 |

The original dataset is not included in this GitHub repository. Download it from Kaggle before running the data conversion and training steps.

## 4. Project Structure

```text
RoadGuard-Project/
│
├── explore.ipynb
├── convert.py
├── train.ipynb
├── count_compliance.py
│
├── README.md
├── requirements.txt
│
├── baseline_preds/
│
├── yolo_dataset/
│   └── data.yaml
│
├── runs/
│   └── helmet/
│       └── train/
│           ├── results.csv
│           └── weights/
│               └── best.pt
│
├── tests/
│   ├── test_pipeline.py
│   └── fixtures/
│       ├── helmet_1.png
│       ├── helmet_2.png
│       ├── helmet_3.png
│       ├── no_helmet_1.png
│       └── no_riders.png
│
├── class_balance.png
├── sample_grid.png
├── confusion_matrix.png
├── confusion_matrix_conf025.png
├── model_comparison.csv
├── model_comparison.png
│
├── compliance_report.csv
├── compliance_summary.txt
├── compliance_chart.png
│
└── worst_5/
```

The dataset images and original annotations are downloaded separately and are not committed to the repository.

## 5. Project Chapters

### Chapter 1 – Data Exploration and Baseline

**Notebook:** `explore.ipynb`

This chapter focuses on understanding the dataset and evaluating a pretrained YOLOv8n model.

Tasks performed:

- Count the dataset images and class annotations.
- Analyze helmet and without-helmet class distribution.
- Generate a class distribution visualization.
- Display sample images with ground-truth bounding boxes.
- Run pretrained YOLOv8n baseline detection on 10 images.
- Save annotated baseline predictions in `baseline_preds/`.
- Analyze detected classes and evaluate baseline mAP50.

**Generated outputs:**

- `class_balance.png`
- `sample_grid.png`
- `baseline_preds/`

### Chapter 2 – Data Conversion, Fine-tuning and Evaluation

**Files:** `convert.py` and `train.ipynb`

This chapter converts the original PASCAL VOC annotations into YOLO format and fine-tunes YOLOv8n.

Tasks performed:

- Validate XML annotations.
- Identify invalid bounding boxes and exclude affected images.
- Convert VOC bounding boxes into normalized YOLO format.
- Map classes as follows:
  - `helmet = 0`
  - `without_helmet = 1`
- Split the cleaned dataset into 80% training and 20% validation using random seed 42.
- Configure the YOLO dataset through `yolo_dataset/data.yaml`.
- Fine-tune pretrained YOLOv8n.
- Evaluate the trained model on the validation dataset.
- Generate a confusion matrix and before-and-after performance comparison.

**Training Configuration:**

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 30 |
| Image size | 416 |
| Batch size | 16 |
| Random seed | 42 |
| Confidence threshold | 0.25 |
| Training platform | Kaggle |
| Training GPU | NVIDIA Tesla T4 |

**Generated outputs:**

- `convert.py`
- `train.ipynb`
- `yolo_dataset/data.yaml`
- `runs/helmet/train/weights/best.pt`
- `confusion_matrix.png`
- `confusion_matrix_conf025.png`
- `model_comparison.csv`
- `model_comparison.png`

### Chapter 3 – Helmet Compliance Counting and Reporting

**Files:** `count_compliance.py` and `tests/test_pipeline.py`

This chapter uses the trained YOLOv8n model to detect riders and calculate helmet compliance.

Tasks performed:

- Load the trained YOLOv8n model.
- Detect helmet and without-helmet instances.
- Count riders in each category.
- Calculate helmet compliance percentages.
- Process the validation dataset.
- Generate a structured CSV compliance report.
- Calculate overall compliance statistics.
- Identify and save the five worst compliance images.
- Create automated tests using pytest.

**Generated outputs:**

- `compliance_report.csv`
- `compliance_summary.txt`
- `compliance_chart.png`
- `worst_5/`
- `tests/test_pipeline.py`

Five fixture images are included in `tests/fixtures/`:

- Three helmet images.
- One without-helmet image.
- One no-riders image.

## 6. Model Performance

The fine-tuned YOLOv8n model achieved the following recorded validation results:

| Metric | Result |
|---|---:|
| Precision | 80.71% |
| Recall | 77.44% |
| mAP50 | 84.06% |
| mAP50-95 | 50.06% |

The validation mAP50 of 84.06% exceeds the assignment's required threshold of 80%.

## 7. Helmet Compliance Results

The compliance pipeline processed 150 validation images.

| Parameter | Result |
|---|---:|
| Images processed | 150 |
| Helmet detections | 201 |
| Without-helmet detections | 105 |
| Total rider detections | 306 |
| Overall predicted compliance | 65.69% |

These figures are based on model-predicted detections on the validation dataset. They should not be interpreted as real-world population statistics.

## 8. Technologies Used

- Python
- YOLOv8n
- Ultralytics
- PyTorch
- NumPy
- Matplotlib
- Pillow
- XML parsing
- pytest
- Kaggle
- Git and GitHub

## 9. Installation

### Clone the Repository

```bash
git clone https://github.com/Monikagowda2005/RoadGuard-Project.git
cd RoadGuard-Project
```

### Install Dependencies

Install the required dependencies using the command specified in the assignment:

```bash
uv pip install ultralytics pillow matplotlib pytest
```

Alternatively, install all project dependencies from `requirements.txt`:

```bash
uv pip install -r requirements.txt
```

## 10. Execution Instructions

### Chapter 1 – Data Exploration

1. Download the Helmet Detection dataset from Kaggle.
2. Open `explore.ipynb`.
3. Configure the dataset location.
4. Execute the notebook sequentially.
5. Review the class distribution, sample images and baseline predictions.

### Chapter 2 – Model Training

1. Configure the dataset paths in `convert.py`.
2. Run `convert.py` to convert VOC annotations into YOLO format.
3. Verify the generated YOLO dataset and configuration.
4. Open `train.ipynb`.
5. Execute the training and evaluation steps.
6. Review the trained model, confusion matrix and performance comparison.

### Chapter 3 – Compliance Reporting

1. Make sure the trained model weights are available at `runs/helmet/train/weights/best.pt`.
2. Configure the required model and dataset paths in `count_compliance.py`.
3. Run the compliance counting pipeline.
4. Review the generated CSV report, summary and worst-five images.

### Run Automated Tests

From the project root directory, execute:

```bash
python -m pytest -q
```

The project test suite contains 27 tests covering:

- Annotation conversion and validation.
- Dataset configuration.
- Model loading.
- Rider counting.
- Compliance calculation.
- Fixture image verification.
- Model inference.
- CSV report generation.
- Summary calculations.
- Worst-five image selection.

**Recorded test result: 27 passed.**

## 11. GitHub Chapter Tags

The project is organized into three chapter milestones:

| Git Tag | Chapter |
|---|---|
| `ch01` | Data Exploration and Baseline |
| `ch02` | Data Conversion, Fine-tuning and Evaluation |
| `ch03` | Compliance Counting, Reporting and Testing |

Each tag identifies the corresponding completed chapter commit.

## Chapter-wise Submission

| Chapter | Description | Chapter Changes |
|---|---|---|
| Chapter 1 | Data Exploration and Baseline | [View Chapter 1](https://github.com/Monikagowda2005/RoadGuard-Project/commit/70eeb35) |
| Chapter 2 | YOLO Conversion, Training and Evaluation | [View Chapter 2](https://github.com/Monikagowda2005/RoadGuard-Project/commit/1d840fe) |
| Chapter 3 | Compliance Reporting and Testing | [View Chapter 3](https://github.com/Monikagowda2005/RoadGuard-Project/commit/9818acc) |


## 12. Conclusion

RoadGuard demonstrates the application of deep learning and computer vision for automated helmet detection and compliance analysis.

The project covers the complete workflow, from dataset exploration and annotation conversion to YOLOv8n training, model evaluation, compliance reporting and automated testing.

The fine-tuned model achieved a recorded validation mAP50 of 84.06%, exceeding the required 80% threshold. The completed project also includes a compliance reporting pipeline and 27 automated tests.
