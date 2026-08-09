# 🩺 Chronic Kidney Disease Prediction System

A **Streamlit** web application that predicts whether a patient is likely to have Chronic Kidney Disease based on laboratory values, using a **K-Nearest Neighbors (KNN)** machine learning model.

## Features

- Interactive form to input 10 key laboratory parameters
- Predictions classified into 5 risk levels:
  - 🚨 Severe Disease
  - 🔴 High Risk
  - 🟠 Moderate Risk
  - 🟡 Low Risk
  - ✅ No Disease
- Clean, responsive UI built with Streamlit

## Tech Stack

- **Python**
- **Streamlit** (web UI)
- **scikit-learn** (KNN model training)
- **joblib** (model persistence)
- **pandas / numpy** (data handling)

## Project Structure

```
├── kidney.py                 # Streamlit web application
├── kidney_case.ipynb         # Model training notebook (full features)
├── feature_base.ipynb        # Model training notebook (top 10 features)
├── kidney_disease_dataset.csv# Dataset
├── requirements.txt          # Python dependencies
└── .gitignore
```

> **Note:** The trained model files (`model.pk1`, `scaler.pk1`, `label_encoder.pk1`) are large binaries and are excluded from version control via `.gitignore`. You can retrain them using the provided Jupyter notebooks.

## Setup & Run Locally

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd heart-desease-project
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app**
   ```bash
   streamlit run kidney.py
   ```

## Model Details

- **Algorithm:** K-Nearest Neighbors (KNN)
- **Neighbors:** 19
- **Accuracy:** ~81%
- **Top Features:** 10 laboratory values

## License

This project is for educational purposes.
