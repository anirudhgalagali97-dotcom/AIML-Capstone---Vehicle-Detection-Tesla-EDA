# 🚗 AIML Capstone Project: Autonomous Driving

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A comprehensive AIML capstone project focusing on autonomous driving technology, consisting of two distinct parts:

1. **Part 1: Vehicle Detection** - Custom YOLOv8 training pipeline for real-time vehicle detection
2. **Part 2: Tesla Autopilot Analysis** - Data analysis of Tesla autopilot-related accidents

---

## 📋 Project Overview

### Part 1: Vehicle Detection (Object Detection Training Pipeline)

**Objective:** Develop an AI model using deep learning to detect and localize vehicles in images using bounding boxes.

**Approach:**
- **Full Training Pipeline** - Actually train a YOLOv8 model on custom data
- Dataset preparation with train/val split
- Custom model fine-tuning with configurable hyperparameters
- Evaluation with mAP50, mAP50-95, and confusion matrices

**Pipeline Steps:**
1. **Dataset Preparation** (`prepare_dataset.py`) - Organize images into YOLO format
2. **Configuration** (`data.yaml`) - Define dataset paths and classes
3. **Training** (`train_model.py`) - Fine-tune YOLOv8 on custom data
4. **Evaluation** (`evaluate_model.py`) - Extract mAP50 and confusion matrices

**Key Features:**
- Custom model training (not just inference!)
- Bounding box localization
- Support for multiple vehicle types (cars, trucks, buses, motorcycles)
- mAP50 and mAP50-95 metrics extraction
- Confusion matrix visualization

### Part 2: Tesla Autopilot Data Analysis

**Objective:** Analyze Tesla autopilot usage and its effect on road safety.

**Dataset:** Tesla-Deaths.csv containing accident records with:
- Accident details (date, location, description)
- Death counts and victim information
- Vehicle models involved
- Autopilot status verification

**Analysis Includes:**
- Temporal analysis (yearly, monthly trends)
- Geographic distribution by country and state
- Model-wise accident distribution
- Correlation analysis between variables

### Deep-Dive EDA Tasks (Part 2):
1. **Data Pruning & Cleaning** - Drop zero-variance columns, high-null columns, administrative columns
2. **Spatiotemporal Analysis** - Events per year, avg events per day by state/country, faceted time-series
3. **Fatality Proportions** - Tesla driver death %, occupant death %, one or more occupants died
4. **Vulnerable Road Users** - Cyclist/pedestrian distribution, cross-tabulation with occupant deaths
5. **Autopilot Verification** - Verified autopilot deaths vs unconfirmed, grouped by Model

---

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- GPU recommended for training (CUDA-compatible)

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/autonomous-driving-capstone.git
cd autonomous-driving-capstone
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# OR: source venv/bin/activate  # On Linux/Mac
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **For Part 1 (Vehicle Detection Training):**
   - Place your `Images.zip` file in the project root
   - (Optional) Place label files if you have annotations

---

## 🚀 Training Pipeline (Part 1)

### Step 1: Prepare Dataset

```bash
python prepare_dataset.py
```

This will:
- Extract images from `Images.zip`
- Split into train (80%) / val (20%) folders
- Create YOLO-required folder structure:
  ```
  dataset/
  ├── train/
  │   ├── images/
  │   └── labels/
  └── val/
      ├── images/
      └── labels/
  ```

**Note:** If you don't have label files, the script includes a function to generate pseudo-labels using a pre-trained model.

### Step 2: Configure Dataset

Edit `data.yaml` to match your dataset:
```yaml
path: dataset
train: train/images
val: val/images
nc: 8
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
```

### Step 3: Train the Model

```bash
# Default training (50 epochs)
python train_model.py

# Custom training options
python train_model.py --epochs 100 --batch 8 --model yolov8s.pt
```

Training options:
- `--epochs` - Number of training epochs (default: 50)
- `--batch` - Batch size (default: 16, reduce if OOM)
- `--model` - Model variant: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

### Step 4: Evaluate the Model

```bash
python evaluate_model.py
```

This will generate:
- Training metrics plots (mAP50, mAP50-95, Precision, Recall)
- Loss curves
- Confusion matrix
- Results saved to `evaluation_results/`

---

## 📈 Part 2: Tesla Autopilot Analysis

### Running the Analysis

```bash
python part2_data_analysis.py
```

This will execute all 5 Deep-Dive EDA tasks:

1. **Data Pruning & Cleaning** - Identifies and removes zero-variance columns, high-null columns (>50%), and administrative columns (Source, Note, Deceased 1-4)

2. **Spatiotemporal Analysis** - Shows events per year, average events per day by state and country, with faceted time-series charts for top 5 states

3. **Fatality Proportions** - Calculates exact percentages:
   - Tesla driver death percentage
   - Occupant death percentage  
   - Events where one or more occupants died

4. **Vulnerable Road Users** - Analyzes cyclist/pedestrian involvement with cross-tabulation showing occupant deaths in accidents with cyclists/pedestrians

5. **Autopilot Verification** - Shows distribution of verified autopilot deaths vs unconfirmed, grouped by Tesla Model

### Output
- Console logs with detailed statistics
- Multiple visualization charts:
  - Events per year (line chart)
  - Average events per day by country (bar chart)
  - Faceted time-series by state
  - Fatality proportions (bar chart)
  - Vulnerable road users heatmap
  - Autopilot verification pie chart

---

## 📁 Project Structure

```
autonomous-driving-capstone/
├── README.md                      # This file (complete documentation)
├── LICENSE                        # MIT License
├── requirements.txt               # Python dependencies
├── .gitignore                    # Git ignore patterns
├── setup.py                      # Package setup
├── CONTRIBUTING.md               # Contribution guidelines
│
├── data.yaml                     # YOLO dataset configuration
│
├── prepare_dataset.py            # Step 1: Dataset preparation
├── train_model.py                # Step 2: YOLOv8 training
├── evaluate_model.py             # Step 3: Model evaluation
│
├── part2_data_analysis.py       # Part 2: Deep-Dive EDA
├── FINAL.ipynb                   # Complete Jupyter Notebook
│
├── problem_statement.txt         # Project problem statement
│
├── .github/workflows/ci.yml     # CI/CD pipeline
│
└── dataset/                      # (Created after running prepare_dataset.py)
    ├── train/
    │   ├── images/
    │   └── labels/
    └── val/
        ├── images/
        └── labels/
```

---

## 📊 Key Findings

### Part 1: Vehicle Detection Training
- Full YOLOv8 training pipeline implemented
- Custom fine-tuning on vehicle dataset
- mAP50 metrics extraction and visualization
- Confusion matrix generation

### Part 2: Tesla Autopilot Analysis
- Temporal trends in Tesla-related accidents
- Geographic distribution patterns
- Model-wise accident distribution
- Correlation insights

---

## 🔧 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| ultralytics | ≥8.0.0 | YOLOv8 object detection |
| torch | ≥2.0.0 | Deep learning framework |
| opencv-python | ≥4.8.0 | Image processing |
| pandas | ≥2.0.0 | Data manipulation |
| matplotlib | ≥3.7.0 | Data visualization |
| seaborn | ≥0.12.0 | Statistical graphics |
| pyyaml | ≥6.0 | YAML configuration |

---

## 🎓 Educational Context

This project was developed as part of the AIML Capstone course, demonstrating:

- **Computer Vision** fundamentals
- **Object Detection** techniques (YOLO)
- **Model Training** pipeline (not just inference!)
- **Data Analysis** and Visualization
- Real-world AI applications

### Training Pipeline Learning Outcomes:
1. Dataset preparation and structuring
2. YOLO configuration (data.yaml)
3. Model fine-tuning with custom data
4. Hyperparameter optimization
5. Model evaluation metrics (mAP, confusion matrix)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8
- **Tesla** for accident data transparency
- Course instructors and peers for guidance

---

*Last Updated: March 2026*
