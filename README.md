
# Chronic Kidney Disease Classification System

## Live Demo

[![Streamlit App](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://kidney-disease-prediction-system-fidap.streamlit.app/)

[Launch Application](https://kidney-disease-prediction-system-fidap.streamlit.app/)

An end-to-end machine learning research application for
chronic kidney disease (CKD) classification using clinical
and laboratory features from the UCI CKD dataset.

The project demonstrates reproducible machine learning,
model comparison, integrated preprocessing, evaluation,
and interactive model inference through Streamlit.

## Features

- Comparison of eight machine learning configurations
- Five-fold stratified cross-validation
- Integrated numerical and categorical preprocessing
- Automatic missing-value imputation
- Model selection based on cross-validation performance
- Interactive Streamlit assessment interface
- Dynamic model performance dashboard
- Reusable prediction and input validation functions
- Explicit class mapping and evaluation metadata

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Joblib | Model persistence |
| Streamlit | Interactive web application |
| Git and GitHub | Version control |

## Dataset

The project uses the Chronic Kidney Disease dataset
from the UCI Machine Learning Repository.

| Property | Details |
|---|---|
| Dataset ID | 336 |
| Records | 400 |
| Input features | 24 |
| Numerical features | 14 |
| Categorical features | 10 |
| CKD records | 250 |
| Not CKD records | 150 |
| Classification | Binary |
| License | CC BY 4.0 |

Source:

[UCI Chronic Kidney Disease Dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)

Dataset DOI: https://doi.org/10.24432/C5G020

## Machine Learning Workflow

1. Load and validate the dataset.
2. Clean inconsistent target labels.
3. Encode target classes.
4. Perform an 80/20 stratified train-test split.
5. Construct preprocessing pipelines.
6. Compare candidate models using five-fold cross-validation
   on the training partition.
7. Select the best model using mean CV balanced accuracy,
   with macro F1-score as the secondary criterion.
8. Fit the selected pipeline on the training partition.
9. Evaluate the selected model on the test partition.
10. Save the trained pipeline and evaluation reports.
11. Integrate the artifacts into the Streamlit application.

## Preprocessing

### Numerical Features

- Median imputation
- StandardScaler

### Categorical Features

- Most frequent imputation
- OneHotEncoder with unknown-category handling

Preprocessing is integrated into the machine learning
pipeline so that learned transformations are fitted
within the training folds during cross-validation.

## Model Comparison

Models were compared using five-fold stratified
cross-validation on the training partition.

| Model | Mean CV Balanced Accuracy |
|---|---:|
| Logistic Regression | 99.33% |
| SVM RBF | 99.25% |
| Random Forest | 98.92% |
| Gradient Boosting | 97.92% |
| KNN (k=5) | 97.75% |
| KNN (k=10) | 97.25% |
| Decision Tree | 97.08% |
| Dummy Classifier | 50.00% |

Logistic Regression was selected based on the
cross-validation ranking.

## Model Evaluation

### Selected Model: Logistic Regression

| Metric | Result |
|---|---:|
| Training samples | 320 |
| Test samples | 80 |
| Mean CV balanced accuracy | 99.33% |
| CV standard deviation | 0.86 percentage points |
| Test accuracy | 100.00% |
| Test balanced accuracy | 100.00% |
| Test macro F1-score | 1.0000 |
| Test ROC-AUC | 1.0000 |

### Confusion Matrix

Rows represent actual classes and columns represent
predicted classes.

| Actual / Predicted | CKD | Not CKD |
|---|---:|---:|
| CKD | 50 | 0 |
| Not CKD | 0 | 30 |

### Target Encoding

- 0 = CKD
- 1 = Not CKD

The class mapping and confusion matrix labels are
included in the generated evaluation metadata.

## Application

The Streamlit application provides three main sections.

### Kidney Assessment

- Structured clinical and laboratory input fields
- Missing-value handling
- Experimental model classification
- Model-estimated probability
- Input validation
- Reset functionality
![Kidney Assessment](screenshots/assessment.png)

### Model Performance

- Evaluation metrics
- Cross-validation results
- Confusion matrix
- Per-class recall
- Model comparison

![Model Performance](screenshots/performance.png)

### About

- Dataset information
- Project methodology
- Technology stack
- Evaluation limitations

### Prediction Results

![Prediction Results](screenshots/prediction.png)

### Models Comparison

![Model Comparison](screenshots/comparison.png)

## Project Structure

```text
kidney-disease-prediction-system/
|
|-- .streamlit/
|   |-- config.toml
|
|-- models/
|   |-- verified_pipeline.pk1
|
|-- reports/
|   |-- model_comparison.csv
|   |-- verified_metrics.json
|
|-- src/
|   |-- train.py
|
|-- app.py
|-- kidney_ucicsv.csv
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/fida-p/kidney-disease-prediction-system.git
cd kidney-disease-prediction-system
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows using Git Bash:

```bash
source .venv/Scripts/activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Reproducing Model Training

```bash
python src/train.py
```

The training script regenerates:

- models/verified_pipeline.pk1
- reports/verified_metrics.json
- reports/model_comparison.csv

## Software Verification

Manual application testing during development covered:

- Application startup
- Model loading
- Empty input validation
- Prediction generation
- Missing-value handling
- Reset functionality
- Navigation
- Evaluation report loading

## Limitations

- The dataset contains only 400 records.
- Several clinical features contain missing values.
- The test partition was previously examined during
  project development.
- No independent external validation has been performed.
- High test accuracy does not establish real-world
  clinical reliability.
- Model-estimated probabilities are not clinically
  validated patient risk estimates.
- Performance may differ across populations and
  healthcare settings.

## Disclaimer

This project is an educational machine learning research
prototype. It is not a clinically validated medical
device and must not be used for medical diagnosis,
treatment decisions, or patient care.

## Dataset Attribution

Chronic Kidney Disease [Dataset].
UCI Machine Learning Repository.

https://doi.org/10.24432/C5G020

The dataset is distributed under the Creative Commons
Attribution 4.0 International license.

## Author

Developed as a Data Science and Machine Learning
portfolio project.

GitHub: https://github.com/fida-p
