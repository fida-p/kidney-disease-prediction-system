
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# Project configuration

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "verified_pipeline.pk1"
METRICS_PATH = ROOT / "reports" / "verified_metrics.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
DATA_PATH = ROOT / "kidney_ucicsv.csv"

LABELS = {0: "CKD", 1: "Not CKD"}

DISCLAIMER = (
    "Educational research prototype. "
    "Not clinically validated. "
    "Do not use for diagnosis or patient care."
)

GROUPS = {
    "General information": {
        "age": "Age (years)",
        "bp": "Blood pressure (mmHg)",
    },
    "Urine analysis": {
        "sg": "Specific gravity",
        "al": "Albumin grade (0-5)",
        "su": "Sugar grade (0-5)",
        "rbc": "Urine red blood cells",
        "pc": "Pus cells",
        "pcc": "Pus cell clumps",
        "ba": "Bacteria",
    },
    "Blood analysis": {
        "bgr": "Random blood glucose (mg/dL)",
        "bu": "Blood urea (mg/dL)",
        "sc": "Serum creatinine (mg/dL)",
        "sod": "Sodium (mEq/L)",
        "pot": "Potassium (mEq/L)",
        "hemo": "Hemoglobin (g/dL)",
        "pcv": "Packed cell volume (%)",
        "wbcc": "White blood cell count (cells/mm3)",
        "rbcc": "Red blood cell count (millions/mm3)",
    },
    "Medical history": {
        "htn": "Hypertension",
        "dm": "Diabetes mellitus",
        "cad": "Coronary artery disease",
        "appet": "Appetite",
        "pe": "Pedal edema",
        "ane": "Anemia",
    },
}

DISPLAY_OPTIONS = {
    "notpresent": "Not present",
    "not_present": "Not present",
}


# Load model and reports

@st.cache_resource
def load_model(version):
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reports(version):
    with METRICS_PATH.open(encoding="utf-8") as file:
        metrics = json.load(file)

    comparison = pd.read_csv(COMPARISON_PATH)

    return metrics, comparison


@st.cache_data
def load_dataset(version):
    return pd.read_csv(DATA_PATH)


# Extract fitted model metadata

def inspect_pipeline(pipe):

    features = list(pipe.feature_names_in_)

    preprocessor = next(
        step
        for step in pipe.named_steps.values()
        if hasattr(step, "transformers_")
    )

    numeric = []
    categories = {}

    for name, transformer, columns in preprocessor.transformers_:

        if name == "remainder":
            continue

        if isinstance(transformer, str):
            continue

        columns = list(columns)

        steps = getattr(
            transformer,
            "named_steps",
            {}
        )

        encoder = next(
            (
                step
                for step in steps.values()
                if hasattr(step, "categories_")
            ),
            None
        )

        if encoder is None and hasattr(
            transformer, "categories_"
        ):
            encoder = transformer

        if encoder is None:
            numeric.extend(columns)

        else:
            categories.update(
                zip(
                    columns,
                    [list(c) for c in encoder.categories_]
                )
            )

    if set(features) != set(numeric) | set(categories):
        raise ValueError("Unsupported model schema.")

    configured_features = {
        key
        for group in GROUPS.values()
        for key in group
    }

    if set(features) != configured_features:
        raise ValueError(
            "UI metadata does not match model features."
        )

    if set(pipe.classes_) != set(LABELS):
        raise ValueError("Unexpected model classes.")

    return features, numeric, categories


# Validate and prepare input

def build_input(values, features, numeric, categories):

    row = pd.DataFrame(
        [{f: values.get(f) for f in features}],
        columns=features
    )

    for feature in numeric:

        row[feature] = pd.to_numeric(
            row[feature],
            errors="raise"
        ).astype(float)

        if np.isinf(row[feature]).any():
            raise ValueError(
                f"{feature}: Invalid numerical value."
            )

    for feature, options in categories.items():

        value = values.get(feature)

        if value is not None and value not in options:
            raise ValueError(
                f"{feature}: Unsupported category."
            )

        row[feature] = pd.Series(
            [np.nan if value is None else value],
            dtype=object
        )

    if row.isna().all(axis=None):
        raise ValueError(
            "Enter at least one measurement or category."
        )

    return row


# Prediction service


def predict(pipe, row):

    label = int(pipe.predict(row)[0])

    ckd_class = next(
        code for code, name in LABELS.items()
        if name == "CKD"
    )

    positive_index = list(pipe.classes_).index(ckd_class)

    probability = float(
        pipe.predict_proba(row)[0, positive_index]
    )

    return LABELS[label], probability



# Reusable form components

def reset_inputs(features):

    for feature in features:
        st.session_state[f"input_{feature}"] = None

    st.session_state.pop("result", None)


def render_input(feature, label, categories):

    key = f"input_{feature}"

    if feature in categories:

        return st.selectbox(
            label,
            options=categories[feature],
            index=None,
            placeholder="Not provided",
            key=key,
            format_func=lambda value:
                DISPLAY_OPTIONS.get(
                    str(value),
                    str(value).capitalize()
                )
        )

    return st.number_input(
        label,
        value=None,
        step=0.005 if feature == "sg" else 1.0,
        format="%.3f" if feature == "sg" else "%.2f",
        placeholder="Not provided",
        key=key
    )


# Kidney assessment page

def assessment(pipe, features, numeric, categories):

    st.header("Kidney assessment")

    st.caption(
        "Enter dataset-compatible measurements "
        "for experimental classification."
    )

    st.warning(DISCLAIMER)

    st.button(
        "Reset inputs",
        on_click=reset_inputs,
        args=(features,)
    )

    with st.form("assessment"):

        values = {}

        for group, fields in GROUPS.items():

            st.subheader(group)

            columns = st.columns(2)

            for index, (feature, label) in enumerate(
                fields.items()
            ):

                with columns[index % 2]:

                    values[feature] = render_input(
                        feature,
                        label,
                        categories
                    )

            st.divider()

        submitted = st.form_submit_button(
            "Run assessment",
            type="primary"
        )

    if submitted:

        st.session_state.pop("result", None)

        try:

            row = build_input(
                values,
                features,
                numeric,
                categories
            )

            label, probability = predict(pipe, row)

            count = int(
                row.notna().sum(axis=1).iloc[0]
            )

            st.session_state["result"] = (
                label,
                probability,
                count
            )

        except Exception as error:

            st.error(
                f"Assessment could not be completed: {error}"
            )

    if "result" in st.session_state:

        label, probability, count = (
            st.session_state["result"]
        )

        st.subheader("Model output - last submitted assessment")

        st.write(
            f"**Model classification: {label}**"
        )

        st.metric(
            "Model-estimated CKD probability",
            f"{probability:.1%}"
        )

        st.caption(
            "This probability is not a clinically "
            "validated risk estimate."
        )

        st.write(
            f"Measurements supplied: {count} of {len(features)}"
        )

        if count < len(features):

            st.warning(
                "Missing values were imputed by the pipeline. "
                "Incomplete inputs can reduce reliability."
            )

        st.caption(DISCLAIMER)


# Model performance page

def performance(metrics, comparison):

    st.header("Model performance")

    st.caption(
        f"Selected model: {metrics['best_model']}"
    )

    st.subheader("Held-out test results")

    items = [
        ("Accuracy", "test_accuracy", ".2%"),
        ("Balanced accuracy", "test_balanced_accuracy", ".2%"),
        ("Macro F1", "test_macro_f1", ".4f"),
        ("ROC-AUC", "test_roc_auc", ".4f"),
    ]

    columns = st.columns(len(items))

    for col, (label, key, fmt) in zip(columns, items):

        col.metric(
            label,
            format(metrics[key], fmt)
        )

    st.divider()

    matrix = metrics.get("test_confusion_matrix")

    if matrix is not None:

        st.subheader("Confusion matrix")

        labels = metrics.get("confusion_matrix_labels")

        if labels is None:

            labels = [
                f"Class {i + 1}"
                for i in range(len(matrix))
            ]

            st.caption(
                "Recorded matrix order. "
                "The saved report does not specify "
                "the class label order."
            )

        matrix_df = pd.DataFrame(
            matrix,
            index=[f"Actual {x}" for x in labels],
            columns=[f"Predicted {x}" for x in labels]
        )

        st.dataframe(matrix_df)

        st.caption(
            f"Test samples: {np.asarray(matrix).sum()}"
        )

    if "test_per_class_recall" in metrics:

        st.subheader("Per-class recall")

        recall = pd.DataFrame(
            list(metrics["test_per_class_recall"].items()),
            columns=["Class", "Recall"]
        )

        st.dataframe(
            recall,
            hide_index=True
        )

    st.divider()

    st.subheader("Cross-validation results")

    st.metric(
        "Mean CV balanced accuracy",
        f"{metrics['cv_balanced_accuracy_mean']:.2%}"
    )

    if "cv_balanced_accuracy_std" in metrics:

        st.caption(
            "Reported standard deviation: "
            f"{metrics['cv_balanced_accuracy_std']:.2%}"
        )

    st.subheader("Model comparison")

    st.dataframe(
        comparison,
        hide_index=True
    )

    st.caption(
        "Small dataset; no independent "
        "external clinical validation."
    )

# About page

def about(metrics, features):

    st.header("About the project")

    st.markdown(
        "An educational machine learning project using the "
        "[UCI Chronic Kidney Disease dataset]"
        "(https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)."
    )

    if DATA_PATH.exists():

        dataset = load_dataset(
            DATA_PATH.stat().st_mtime_ns
        )

        st.write(
            f"Dataset records: {len(dataset)}"
        )

    st.write(
        f"Input features: {len(features)}"
    )

    st.write(
        f"Selected model: {metrics['best_model']}"
    )

    st.subheader("Methodology")

    st.write(
        "Preprocessing and prediction are handled "
        "by a fitted scikit-learn pipeline."
    )

    st.subheader("Technology stack")

    st.write(
        "Python, Pandas, NumPy, Scikit-learn, "
        "Joblib and Streamlit."
    )

    st.subheader("Limitations")

    st.write(
        "Small dataset, missing measurements and "
        "no independent external clinical validation. "
        "High held-out accuracy does not establish "
        "clinical reliability."
    )

    st.warning(DISCLAIMER)


# Main application

def main():

    st.set_page_config(
        page_title="Kidney Disease Prediction",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown(
        """
        <style>

        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
        }

        h1, h2, h3 {
            letter-spacing: -0.02em;
            margin-top: 0.8rem;
            margin-bottom: 0.5rem;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #DCE5E8;
            padding-top: 1rem;
        }

        [data-testid="stSidebar"] .st-header {
            font-size: 1.25rem;
            margin-bottom: 0.5rem;
        }

        /* Form styling - tighter groups */
        .stForm > div {
            margin-bottom: 0.75rem;
        }

        .stForm > div > div {
            margin-bottom: 0.25rem;
        }

        /* Button styling */
        .stButton > button {
            width: 100%;
            margin-top: 0.5rem;
        }

        /* Metric styling - consistent */
        .metric-value {
            font-size: 1.25rem;
        }

        /* Table styling */
        .dataframe tbody tr {
            border-bottom: 1px solid #E2E8F0;
        }

        .dataframe tbody tr:nth-of-type(odd) {
            background-color: #F8FAFC;
        }

        /* Caption styling */
        .stCaption {
            font-size: 0.75rem;
            color: #666;
            margin-top: 0.25rem;
        }

        /* Reduce default Streamlit spacing */
        .stDivider {
            margin: 0.5rem 0;
        }

        </style>
        """,
        unsafe_allow_html=True
    )

    st.title("Kidney Disease Prediction")

    st.caption(
        "Research system | Educational use only"
    )

    try:

        pipe = load_model(
            MODEL_PATH.stat().st_mtime_ns
        )

        metrics, comparison = load_reports(
            (
                METRICS_PATH.stat().st_mtime_ns,
                COMPARISON_PATH.stat().st_mtime_ns
            )
        )

        features, numeric, categories = inspect_pipeline(
            pipe
        )

        mapping = metrics.get("class_mapping")

        if mapping:

            zero_label = str(
                mapping.get("0", "")
            ).lower().replace(" ", "")

            one_label = str(
                mapping.get("1", "")
            ).lower().replace(" ", "")

            if zero_label != "ckd" or one_label != "notckd":

                raise ValueError(
                    "Report class mapping does not match "
                    "the expected training contract."
                )

    except Exception as error:

        st.error(
            f"Unable to initialise application: {error}"
        )

        st.stop()

    st.sidebar.header("Navigation")

    page = st.sidebar.radio(
        "Go to",
        [
            "Kidney Assessment",
            "Model Performance",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.sidebar.divider()

    st.sidebar.write(
        metrics["best_model"]
    )

    st.sidebar.caption(
        f"{len(features)} input features"
    )

    if page == "Kidney Assessment":

        assessment(
            pipe,
            features,
            numeric,
            categories
        )

    elif page == "Model Performance":

        performance(
            metrics,
            comparison
        )

    else:

        about(
            metrics,
            features
        )


if __name__ == "__main__":
    main()
