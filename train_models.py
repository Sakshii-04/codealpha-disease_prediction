
"""
MediPredict AI
Disease Prediction - Model Training

Datasets:
1. Heart Disease
2. Diabetes
3. Breast Cancer

Algorithms:
1. Logistic Regression
2. Support Vector Machine
3. Random Forest
4. XGBoost (optional)

Educational project only. Not for medical diagnosis.
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_loader import load_dataset, prepare_target

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

PLOT_DIR = os.path.join(REPORT_DIR, "plots")
METRIC_DIR = os.path.join(REPORT_DIR, "metrics")

for folder in [
    MODEL_DIR,
    REPORT_DIR,
    PLOT_DIR,
    METRIC_DIR
]:
    os.makedirs(folder, exist_ok=True)


# =====================================================
# 1. CREATE MACHINE LEARNING MODELS
# =====================================================

def create_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "SVM": SVC(
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    # XGBoost is optional
    try:

        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    except ImportError:

        print("XGBoost is not installed. Skipping XGBoost.")

    return models


# =====================================================
# 2. BUILD PREPROCESSING PIPELINE
# =====================================================

def build_pipeline(X, classifier):

    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numerical_columns
    ]

    transformers = []

    if numerical_columns:

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ])

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numerical_columns
            )
        )

    if categorical_columns:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    preprocessing = ColumnTransformer(
        transformers=transformers
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])

    return pipeline


# =====================================================
# 3. CREATE SAFE FILE NAMES
# =====================================================

def safe_name(name):

    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


# =====================================================
# 4. FEATURE DEFAULTS FOR STREAMLIT APP
# =====================================================

def get_feature_defaults(X):

    defaults = {}

    options = {}

    for column in X.columns:

        if pd.api.types.is_numeric_dtype(X[column]):

            median_value = X[column].median()

            defaults[column] = (
                float(median_value)
                if pd.notna(median_value)
                else 0.0
            )

        else:

            values = X[column].dropna().astype(str)

            if not values.empty:

                mode_values = values.mode()

                defaults[column] = (
                    str(mode_values.iloc[0])
                    if not mode_values.empty
                    else ""
                )

                options[column] = sorted(
                    values.unique().tolist()
                )

            else:

                defaults[column] = ""
                options[column] = []

    return defaults, options


# =====================================================
# 5. EVALUATE MODEL
# =====================================================

def evaluate_model(
    name,
    model_name,
    pipeline,
    X_test,
    y_test,
    disease_plot_folder
):

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {

        "Disease": name,

        "Model": model_name,

        "Accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "Precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "F1 Score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "ROC AUC": float(
            roc_auc_score(
                y_test,
                probabilities
            )
        )
    }

    file_prefix = safe_name(model_name)

    disease_prefix = safe_name(name)

    # -------------------------------
    # Confusion Matrix
    # -------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Class 0", "Class 1"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{name} - {model_name} Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            disease_plot_folder,
            f"{file_prefix}_confusion_matrix.png"
        ),
        dpi=150
    )

    plt.close(fig)

    # -------------------------------
    # ROC Curve
    # -------------------------------

    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        ax=ax
    )

    ax.set_title(
        f"{name} - {model_name} ROC Curve"
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            disease_plot_folder,
            f"{file_prefix}_roc_curve.png"
        ),
        dpi=150
    )

    plt.close(fig)

    return metrics


# =====================================================
# 6. TRAIN ONE DISEASE DATASET
# =====================================================

def train_disease(name):

    print("\n")
    print("=" * 60)
    print(f"TRAINING: {name}")
    print("=" * 60)

    # Load dataset
    df = load_dataset(name)

    # Prepare target labels
    df = prepare_target(name, df)

    if df.empty:

        raise ValueError(
            f"{name}: dataset is empty."
        )

    target = df.columns[-1]

    X = df.drop(
        columns=[target]
    ).copy()

    y = df[target].astype(int)

    # Clean feature values
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove columns containing only missing values
    X = X.dropna(
        axis=1,
        how="all"
    )

    # Remove identifier columns where applicable
    identifier_columns = [
        column
        for column in X.columns
        if str(column).strip().lower()
        in ["id", "id_number"]
    ]

    X = X.drop(
        columns=identifier_columns,
        errors="ignore"
    )

    if X.shape[1] == 0:

        raise ValueError(
            f"{name}: no usable features found."
        )

    if y.nunique() != 2:

        raise ValueError(
            f"{name}: target must contain two classes."
        )

    if y.value_counts().min() < 2:

        raise ValueError(
            f"{name}: insufficient samples in one class."
        )

    print("Dataset shape:", df.shape)
    print("Features:", X.shape[1])
    print("Target distribution:")
    print(y.value_counts())

    # -------------------------------
    # Train / Test Split
    # -------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # -------------------------------
    # Create Output Folders
    # -------------------------------

    disease_folder = os.path.join(
        MODEL_DIR,
        safe_name(name)
    )

    disease_plot_folder = os.path.join(
        PLOT_DIR,
        safe_name(name)
    )

    disease_metric_folder = os.path.join(
        METRIC_DIR,
        safe_name(name)
    )

    os.makedirs(disease_folder, exist_ok=True)
    os.makedirs(disease_plot_folder, exist_ok=True)
    os.makedirs(disease_metric_folder, exist_ok=True)

    # -------------------------------
    # Train All Models
    # -------------------------------

    results = []

    trained_models = {}

    model_dictionary = create_models()

    for model_name, classifier in model_dictionary.items():

        print("\n" + "-" * 45)
        print("Training:", model_name)
        print("-" * 45)

        try:

            pipeline = build_pipeline(
                X,
                classifier
            )

            pipeline.fit(
                X_train,
                y_train
            )

            metrics = evaluate_model(
                name,
                model_name,
                pipeline,
                X_test,
                y_test,
                disease_plot_folder
            )

            results.append(metrics)

            trained_models[model_name] = pipeline

            # Save each individual trained model
            individual_model_path = os.path.join(
                disease_folder,
                safe_name(model_name) + ".joblib"
            )

            joblib.dump(
                pipeline,
                individual_model_path
            )

            print("Model saved:", individual_model_path)

            print(
                "Accuracy:",
                round(metrics["Accuracy"], 4)
            )

            print(
                "F1 Score:",
                round(metrics["F1 Score"], 4)
            )

            print(
                "ROC AUC:",
                round(metrics["ROC AUC"], 4)
            )

        except Exception as error:

            print(
                f"ERROR in {model_name}: {error}"
            )

    if not results:

        raise RuntimeError(
            f"No models trained successfully for {name}."
        )

    # -------------------------------
    # Select Best Model
    # -------------------------------

    best_result = max(
        results,
        key=lambda item: item["F1 Score"]
    )

    best_model_name = best_result["Model"]

    best_pipeline = trained_models[best_model_name]

    # -------------------------------
    # Prepare App Feature Information
    # -------------------------------

    feature_defaults, feature_options = (
        get_feature_defaults(X)
    )

    # -------------------------------
    # Save Best Model Bundle
    # -------------------------------

    bundle = {

        "pipeline": best_pipeline,

        "features": X.columns.tolist(),

        "feature_defaults": feature_defaults,

        "feature_options": feature_options,

        "model_name": best_model_name,

        "metrics": best_result,

        "dataset_name": name,

        "target_name": target
    }

    best_model_path = os.path.join(
        disease_folder,
        "best_model.joblib"
    )

    joblib.dump(
        bundle,
        best_model_path
    )

    # -------------------------------
    # Save Model Comparison
    # -------------------------------

    comparison = pd.DataFrame(results)

    comparison_path = os.path.join(
        disease_metric_folder,
        "model_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    # -------------------------------
    # Save Best Model Metrics
    # -------------------------------

    best_metrics_path = os.path.join(
        disease_metric_folder,
        "best_model_metrics.json"
    )

    with open(
        best_metrics_path,
        "w"
    ) as file:

        json.dump(
            best_result,
            file,
            indent=4
        )

    # -------------------------------
    # Print Results
    # -------------------------------

    print("\n" + "=" * 60)

    print(f"BEST MODEL FOR {name.upper()}")

    print("=" * 60)

    print("Model:", best_model_name)

    print(comparison.to_string(index=False))

    print("\nBest model saved:")
    print(best_model_path)

    return comparison


# =====================================================
# 7. TRAIN ALL THREE DISEASE DATASETS
# =====================================================

if __name__ == "__main__":

    disease_names = [

        "Heart Disease",

        "Diabetes",

        "Breast Cancer"

    ]

    all_results = []

    successful_diseases = []

    failed_diseases = []

    for disease in disease_names:

        try:

            result = train_disease(disease)

            all_results.append(result)

            successful_diseases.append(disease)

        except Exception as error:

            failed_diseases.append(disease)

            print("\n")
            print("!" * 60)

            print(
                f"ERROR TRAINING {disease}: {error}"
            )

            print("!" * 60)

    # -------------------------------
    # Save Combined Comparison
    # -------------------------------

    if all_results:

        final_results = pd.concat(
            all_results,
            ignore_index=True
        )

        final_path = os.path.join(
            REPORT_DIR,
            "all_model_comparison.csv"
        )

        final_results.to_csv(
            final_path,
            index=False
        )

        print("\n")
        print("=" * 60)

        print("OVERALL MODEL COMPARISON")

        print("=" * 60)

        print(
            final_results.to_string(index=False)
        )

    # -------------------------------
    # Final Training Summary
    # -------------------------------

    print("\n")
    print("=" * 60)

    print("TRAINING SUMMARY")

    print("=" * 60)

    print("\nSuccessful datasets:")

    for disease in successful_diseases:

        print("SUCCESS:", disease)

    print("\nFailed datasets:")

    if failed_diseases:

        for disease in failed_diseases:

            print("FAILED:", disease)

    else:

        print("None")

    if len(successful_diseases) == 3:

        print("\nALL THREE DATASETS TRAINED SUCCESSFULLY!")

    else:

        print(
            "\nSome datasets need attention. "
            "Check the errors above."
        )

    print("\nTraining process finished.")
