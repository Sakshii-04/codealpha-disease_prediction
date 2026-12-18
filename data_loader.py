
import os
import pandas as pd
from ucimlrepo import fetch_ucirepo


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


# =====================================================
# 2. DATASET CONFIGURATION
# =====================================================

DATASETS = {
    "Heart Disease": {
        "id": 45,
        "folder": "heart"
    },
    "Diabetes": {
        "id": None,
        "folder": "diabetes"
    },
    "Breast Cancer": {
        "id": 17,
        "folder": "breast_cancer"
    }
}


# =====================================================
# 3. DIABETES DATASET LOADER
# =====================================================

def load_diabetes_dataset(csv_path):

    url = (
        "https://raw.githubusercontent.com/"
        "jbrownlee/Datasets/master/"
        "pima-indians-diabetes.data.csv"
    )

    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome"
    ]

    print("Downloading Pima Diabetes dataset...")

    df = pd.read_csv(
        url,
        header=None,
        names=columns
    )

    df.to_csv(csv_path, index=False)

    print("Diabetes dataset downloaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# =====================================================
# 4. GENERAL DATASET LOADER
# =====================================================

def load_dataset(name, force_download=False):

    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")

    config = DATASETS[name]

    folder = os.path.join(DATA_DIR, config["folder"])
    os.makedirs(folder, exist_ok=True)

    csv_path = os.path.join(folder, "dataset.csv")

    # Use existing CSV when available
    if os.path.exists(csv_path) and not force_download:
        print(f"Loading existing {name} dataset...")
        return pd.read_csv(csv_path)

    # Diabetes uses a separate public dataset source
    if name == "Diabetes":
        return load_diabetes_dataset(csv_path)

    # Heart Disease and Breast Cancer use UCI
    print(f"Downloading {name} dataset from UCI...")

    dataset = fetch_ucirepo(id=config["id"])

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    if y.shape[1] != 1:
        raise ValueError(
            f"Expected one target column for {name}"
        )

    target_name = str(y.columns[0])

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    # Remove the non-informative ID column from breast cancer data
    if name == "Breast Cancer":
        id_columns = [
            col for col in X.columns
            if str(col).strip().lower() in ["id", "id_number"]
        ]
        X = X.drop(columns=id_columns)

    df = X.copy()
    df[target_name] = y.iloc[:, 0]

    df.to_csv(csv_path, index=False)

    print(f"{name} dataset downloaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# =====================================================
# 5. TARGET PREPARATION
# =====================================================

def prepare_target(name, df):

    df = df.copy()

    if df.empty:
        raise ValueError(f"{name} dataset is empty.")

    target = df.columns[-1]

    # -------------------------------------------------
    # HEART DISEASE
    # -------------------------------------------------

    if name == "Heart Disease":

        df[target] = pd.to_numeric(
            df[target],
            errors="coerce"
        )

        df = df.dropna(subset=[target])

        # 0 = absence, greater than 0 = presence
        df[target] = (
            df[target] > 0
        ).astype(int)

    # -------------------------------------------------
    # DIABETES
    # -------------------------------------------------

    elif name == "Diabetes":

        raw = (
            df[target]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        label_map = {
            "tested_positive": 1,
            "tested_negative": 0,
            "positive": 1,
            "negative": 0
        }

        mapped = raw.map(label_map)

        # Also support numeric labels such as 0, 1, 0.0, 1.0
        numeric = pd.to_numeric(
            raw,
            errors="coerce"
        )

        df[target] = mapped.where(
            mapped.notna(),
            numeric
        )

        df = df.dropna(subset=[target])

        if not df[target].isin([0, 1]).all():
            raise ValueError(
                "Diabetes target must contain only 0 and 1."
            )

        df[target] = df[target].astype(int)

    # -------------------------------------------------
    # BREAST CANCER
    # -------------------------------------------------

    elif name == "Breast Cancer":

        df[target] = (
            df[target]
            .astype(str)
            .str.strip()
            .str.upper()
            .map({
                "M": 1,
                "B": 0
            })
        )

        df = df.dropna(subset=[target])
        df[target] = df[target].astype(int)

    else:
        raise ValueError(f"Unknown dataset: {name}")

    if df.empty:
        raise ValueError(
            f"No valid records found for {name}."
        )

    return df
