
"""Train and evaluate the CKD classification pipeline."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# Project configuration

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "kidney_ucicsv.csv"
MODEL_PATH = ROOT / "models" / "verified_pipeline.pk1"
METRICS_PATH = ROOT / "reports" / "verified_metrics.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "class"

NUMERICAL_FEATURES = [
    "age", "bp", "sg", "al", "su",
    "bgr", "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wbcc", "rbcc",
]

CATEGORICAL_FEATURES = [
    "rbc", "pc", "pcc", "ba", "htn",
    "dm", "cad", "appet", "pe", "ane",
]


def load_dataset():
    """Load and validate the UCI CKD dataset."""

    df = pd.read_csv(DATA_PATH)

    df[TARGET] = (
        df[TARGET]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("\t", "", regex=False)
    )

    expected_features = set(
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    )

    X = df.drop(columns=[TARGET]).copy()

    if set(X.columns) != expected_features:
        raise ValueError("Unexpected dataset feature schema.")

    if set(df[TARGET].unique()) != {"ckd", "notckd"}:
        raise ValueError("Unexpected target labels.")

    if df.duplicated().any():
        raise ValueError(
            "Duplicate records found. Review before splitting."
        )

    encoder = LabelEncoder()

    y = encoder.fit_transform(df[TARGET])

    print("Dataset shape:", df.shape)
    print("\nTarget distribution:")
    print(df[TARGET].value_counts())

    print("\nClass mapping:")
    print(dict(enumerate(encoder.classes_)))

    return X, y, encoder


def create_preprocessor():
    """Create the preprocessing pipeline."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    return ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            NUMERICAL_FEATURES,
        ),
        (
            "cat",
            categorical_pipeline,
            CATEGORICAL_FEATURES,
        ),
    ])


def get_models():
    """Return candidate classification models."""

    return {
        "Dummy": DummyClassifier(
            strategy="most_frequent",
            random_state=RANDOM_STATE,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "KNN k=5": KNeighborsClassifier(
            n_neighbors=5
        ),
        "KNN k=10": KNeighborsClassifier(
            n_neighbors=10
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
        "SVM RBF": SVC(
            kernel="rbf",
            random_state=RANDOM_STATE,
        ),
    }


def create_pipeline(model):
    """Combine preprocessing and classification."""

    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", clone(model)),
    ])


def compare_models(models, X_train, y_train):
    """Compare candidates using training data only."""

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "roc_auc": "roc_auc",
    }

    results = []

    for name, model in models.items():

        pipeline = create_pipeline(model)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            scoring=scoring,
            cv=cv,
            error_score="raise",
        )

        result = {"model": name}

        for metric in scoring:

            values = scores[f"test_{metric}"]

            result[f"cv_{metric}_mean"] = float(
                np.mean(values)
            )

            result[f"cv_{metric}_std"] = float(
                np.std(values)
            )

        results.append(result)

        print(
            f"{name:22s} | "
            f"CV balanced accuracy: "
            f"{result['cv_balanced_accuracy_mean']:.4f} "
            f"(SD: {result['cv_balanced_accuracy_std']:.4f})"
        )

    return pd.DataFrame(results).sort_values(
        by=[
            "cv_balanced_accuracy_mean",
            "cv_macro_f1_mean",
        ],
        ascending=False,
    ).reset_index(drop=True)


def evaluate_model(pipeline, X_test, y_test, encoder):
    """Evaluate only the selected fitted model."""

    predictions = pipeline.predict(X_test)

    ckd_class = int(
        encoder.transform(["ckd"])[0]
    )

    # Evaluate ROC-AUC with CKD as the positive class.

    if hasattr(pipeline, "predict_proba"):

        ckd_index = list(
            pipeline.classes_
        ).index(ckd_class)

        scores = pipeline.predict_proba(
            X_test
        )[:, ckd_index]

    else:

        scores = pipeline.decision_function(X_test)

        if pipeline.classes_[1] != ckd_class:
            scores = -scores

    binary_target = (
        y_test == ckd_class
    ).astype(int)

    class_ids = list(range(len(encoder.classes_)))

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=class_ids,
    )

    recalls = recall_score(
        y_test,
        predictions,
        labels=class_ids,
        average=None,
        zero_division=0,
    )

    return {
        "test_accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "test_balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "test_macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
            )
        ),
        "test_roc_auc": float(
            roc_auc_score(binary_target, scores)
        ),
        "test_per_class_recall": {
            str(name): float(value)
            for name, value in zip(
                encoder.classes_,
                recalls,
            )
        },
        "test_confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=class_ids,
            target_names=encoder.classes_.tolist(),
            output_dict=True,
            zero_division=0,
        ),
    }


def save_artifacts(pipeline, metrics, comparison):
    """Save the trained model and evaluation reports."""

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(pipeline, MODEL_PATH)

    with METRICS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metrics, file, indent=2)

    comparison.to_csv(
        COMPARISON_PATH,
        index=False,
    )

    print("\nSaved artifacts:")
    print(MODEL_PATH)
    print(METRICS_PATH)
    print(COMPARISON_PATH)


def main():
    """Run the complete training workflow."""

    X, y, encoder = load_dataset()

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    models = get_models()

    print("\nTRAINING-ONLY CROSS-VALIDATION")

    comparison = compare_models(
        models,
        X_train,
        y_train,
    )

    best = comparison.iloc[0]

    best_name = str(best["model"])

    print("\nSelected model:", best_name)

    # Model selection is complete before test evaluation.

    pipeline = create_pipeline(
        models[best_name]
    )

    pipeline.fit(X_train, y_train)

    test_results = evaluate_model(
        pipeline,
        X_test,
        y_test,
        encoder,
    )

    metrics = {
        "best_model": best_name,
        "dataset_records": len(X),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "model_configurations": len(models),
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "class_mapping": {
            str(index): str(label)
            for index, label in enumerate(
                encoder.classes_
            )
        },
        "confusion_matrix_labels":
            encoder.classes_.tolist(),
        "feature_names": X.columns.tolist(),
        "cv_balanced_accuracy_mean": float(
            best["cv_balanced_accuracy_mean"]
        ),
        "cv_balanced_accuracy_std": float(
            best["cv_balanced_accuracy_std"]
        ),
        "cv_macro_f1_mean": float(
            best["cv_macro_f1_mean"]
        ),
        "cv_roc_auc_mean": float(
            best["cv_roc_auc_mean"]
        ),
        "cv_roc_auc_std": float(
            best["cv_roc_auc_std"]
        ),
        "evaluation_limitation": (
            "The test partition was previously examined "
            "during project development. No independent "
            "external validation has been performed."
        ),
        **test_results,
    }

    save_artifacts(
        pipeline,
        metrics,
        comparison,
    )

    print("\nFINAL TEST RESULTS")

    print("Best model:", best_name)

    print(
        f"Accuracy: "
        f"{metrics['test_accuracy']:.2%}"
    )

    print(
        f"Balanced accuracy: "
        f"{metrics['test_balanced_accuracy']:.2%}"
    )

    print(
        f"Macro F1: "
        f"{metrics['test_macro_f1']:.4f}"
    )

    print(
        f"ROC-AUC: "
        f"{metrics['test_roc_auc']:.4f}"
    )

    print("\nConfusion matrix:")

    print(
        np.array(
            metrics["test_confusion_matrix"]
        )
    )

    print("\nClass mapping:")
    print(metrics["class_mapping"])

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
