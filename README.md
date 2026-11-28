# RoadGuard – Helmet Compliance Detection System

## Project Overview

RoadGuard is an AI-based helmet detection and compliance monitoring system developed using YOLOv8n. The system detects helmet and without-helmet instances, calculates helmet compliance percentages, and generates structured reports.

## Objectives

- Detect helmet and without-helmet instances.
- Convert PASCAL VOC annotations into YOLO format.
- Fine-tune a pretrained YOLOv8n model.
- Calculate helmet compliance percentages.
- Generate CSV reports and annotated images.
- Validate the pipeline using automated tests.

## Dataset

Source: https://www.kaggle.com/datasets/andrewmvd/helmet-detection

| Parameter | Count |
|---|---:|
| Original images | 764 |
| Original annotations | 1,451 |
| Excluded images | 15 |
| Cleaned dataset | 749 |
| Training images | 599 |
| Validation images | 150 |

## Project Chapters

### Chapter 1 – Data Exploration and Baseline

- Dataset exploration
- Class distribution analysis
- Sample image visualization
- Pretrained YOLOv8n baseline predictions

### Chapter 2 – Dataset Conversion and Model Training

- Annotation validation and dataset cleaning
- XML to YOLO format conversion
- 80/20 dataset splitting
- YOLOv8n model training and evaluation

### Chapter 3 – Compliance Reporting and Testing

- Helmet detection and counting
- Compliance percentage calculation
- CSV report generation
- Worst-five image visualization
- Automated testing using pytest

## Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 30 |
| Image size | 416 |
| Batch size | 16 |
| Random seed | 42 |
| Platform | Kaggle |
| GPU | NVIDIA Tesla T4 |

## Model Performance

| Metric | Result |
|---|---:|
| Precision | 80.71% |
| Recall | 77.44% |
| mAP50 | 84.06% |
| mAP50-95 | 50.06% |

## Compliance Results

| Parameter | Result |
|---|---:|
| Images processed | 150 |
| Helmet detections | 201 |
| Without-helmet detections | 105 |
| Total detections | 306 |
| Overall compliance | 65.69% |
| Automated tests passed | 27/27 |

The results above are based on the recorded notebook execution. Compliance is estimated from model predictions.

## Technologies Used

- Python
- YOLOv8n
- PyTorch
- Ultralytics
- NumPy
- Matplotlib
- Pillow
- pytest
- Kaggle
- Git and GitHub

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Execution

1. Import the project notebook into Kaggle.
2. Add the Helmet Detection Dataset.
3. Enable GPU acceleration and Internet access.
4. Execute the notebook sequentially.
5. Review the generated model, reports and testing results.

## Conclusion

RoadGuard demonstrates the application of deep learning and computer vision for automated helmet compliance analysis. The trained model achieved a recorded validation mAP50 of 84.06%, exceeding the required 80% performance threshold.
