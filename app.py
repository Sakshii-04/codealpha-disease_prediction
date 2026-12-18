
import os
import glob
from datetime import datetime
from io import BytesIO

import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from data_loader import load_dataset, prepare_target
from sklearn.inspection import permutation_importance
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MediPredict AI | Healthcare Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

DISEASES = [
    "Heart Disease",
    "Diabetes",
    "Breast Cancer"
]

ICONS = {
    "Heart Disease": "❤️",
    "Diabetes": "🩸",
    "Breast Cancer": "🔬"
}

DESCRIPTIONS = {
    "Heart Disease": "Cardiovascular benchmark classification.",
    "Diabetes": "Metabolic and glucose benchmark classification.",
    "Breast Cancer": "Cell measurement benchmark classification."
}

CLASS_LABELS = {
    "Heart Disease": {
        0: "Class 0 – No disease indicator",
        1: "Class 1 – Disease indicator"
    },
    "Diabetes": {
        0: "Class 0 – Tested negative",
        1: "Class 1 – Tested positive"
    },
    "Breast Cancer": {
        0: "Class 0 – Benign",
        1: "Class 1 – Malignant"
    }
}


# =========================================================
# 2. SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None


# =========================================================
# 3. CUSTOM CSS
# =========================================================


st.markdown("""
<style>

.stApp {
    background: #0B1220;
    color: #FFFFFF;
}

[data-testid="stHeader"] {
    background: rgba(11,18,32,0.98);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172B46, #101D32);
    border-right: 1px solid #3B5675;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

h1, h2, h3 {
    color: #FFFFFF !important;
}

p, label {
    color: #E2EAF4;
}

.brand {
    font-size: 29px;
    font-weight: 850;
    color: #FFFFFF;
    letter-spacing: -1px;
}

.brand span {
    color: #35E0CF;
}

.brand-sub {
    color: #C1D3E5;
    font-size: 12px;
    letter-spacing: 2px;
    margin-top: 4px;
}

.hero {
    background: linear-gradient(110deg, #18395C, #12617A, #087F83);
    border: 1px solid #3A8DA0;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 34px;
    color: #FFFFFF !important;
    margin-bottom: 8px;
}

.hero p {
    color: #FFFFFF;
    font-size: 15px;
}

.card {
    background: linear-gradient(145deg, #1B304B, #152740);
    border: 1px solid #405B7A;
    border-radius: 17px;
    padding: 21px;
    min-height: 145px;
}

.card-title {
    font-size: 14px;
    color: #D6E2F0;
}

.card-value {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.card-note {
    color: #42E6CF;
    font-size: 12px;
    margin-top: 6px;
}

.disease-card {
    background: #1A304B;
    border: 1px solid #405B7A;
    border-radius: 17px;
    padding: 20px;
    min-height: 160px;
}

.disease-icon {
    font-size: 32px;
}

.disease-name {
    font-size: 19px;
    font-weight: 750;
    color: #FFFFFF;
    margin-top: 12px;
}

.disease-desc {
    color: #D3E0ED;
    font-size: 13px;
    margin-top: 7px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #FFFFFF;
    margin-top: 25px;
    margin-bottom: 16px;
}

.stButton > button {
    background: linear-gradient(90deg, #12B8AE, #27DCC5);
    color: #061A28;
    font-weight: 800;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    min-height: 43px;
}

.stButton > button:hover {
    background: #54F0DA;
    color: #061A28;
}

[data-testid="stForm"] {
    background: #192D47;
    border: 1px solid #405B7A;
    padding: 20px;
    border-radius: 16px;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #203752;
    color: #FFFFFF;
    border-radius: 9px;
}

[data-testid="stMetric"] {
    background: #1A304B;
    padding: 17px;
    border: 1px solid #405B7A;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] {
    color: #DCE8F5 !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #405B7A;
    border-radius: 12px;
}

hr {
    border-color: #405B7A;
}

.footer {
    text-align: center;
    color: #C0D0E0;
    font-size: 12px;
    padding: 25px;
}

/* FIX: Make Streamlit info messages readable */

[data-testid="stAlert"] {
    background: #18324D !important;
    border: 1px solid #35D7C5 !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] p {
    color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 500 !important;
}

[data-testid="stAlert"] svg {
    fill: #35D7C5 !important;
    color: #35D7C5 !important;
}

/* Strong dark theme for Streamlit information boxes */

div[data-testid="stAlert"],
div[data-testid="stAlert"] > div {
    background: #10243B !important;
    background-color: #10243B !important;
    border: 2px solid #00D4AA !important;
    border-radius: 12px !important;
    color: #FFFFFF !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

div[data-testid="stAlert"] svg {
    color: #00D4AA !important;
    fill: #00D4AA !important;
}


</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. DYNAMIC DATA AND MODEL FUNCTIONS
# =========================================================

@st.cache_resource
def load_model(disease):

    path = os.path.join(
        MODEL_DIR,
        disease.lower().replace(" ", "_"),
        "best_model.joblib"
    )

    if not os.path.exists(path):
        return None

    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_data
def get_dataset(disease):

    return load_dataset(disease)


@st.cache_data
def get_comparison():

    path = os.path.join(
        REPORT_DIR,
        "all_model_comparison.csv"
    )

    if os.path.exists(path):
        return pd.read_csv(path)

    return pd.DataFrame()


def get_dataset_record_count(disease):

    try:
        df = get_dataset(disease)
        return len(df)
    except Exception:
        return 0


def get_available_models():

    available = []

    for disease in DISEASES:

        bundle = load_model(disease)

        if bundle is not None:
            available.append(disease)

    return available


def get_total_algorithm_count():

    comparison = get_comparison()

    if not comparison.empty and "Model" in comparison.columns:
        return comparison["Model"].nunique()

    return 0


def get_total_records():

    total = 0

    for disease in DISEASES:
        total += get_dataset_record_count(disease)

    return total


def get_prediction_score(pipeline, input_df):

    """
    Returns the model's class-1 score if available.
    This is not a medical risk estimate.
    """

    if hasattr(pipeline, "predict_proba"):

        probabilities = pipeline.predict_proba(input_df)

        if probabilities.shape[1] > 1:
            return float(probabilities[0][1])

    return None


def get_class_label(disease, prediction):

    try:
        return CLASS_LABELS[disease].get(
            int(prediction),
            f"Class {prediction}"
        )
    except Exception:
        return f"Class {prediction}"


def section(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def page_header(title, description):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def make_chart_dark(fig):

    fig.update_layout(
        paper_bgcolor="#12243A",
        plot_bgcolor="#12243A",
        font_color="#EAF2FA",
        margin=dict(l=20, r=20, t=55, b=20)
    )

    return fig


# =========================================================
# 5. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">MediPredict<span> AI</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-sub">HEALTHCARE INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.divider()

    st.markdown("### MAIN MENU")

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🧠 Disease Prediction",
            "📁 Batch Analysis",
            "📊 Model Analytics",
            "🗂️ Dataset Explorer",
            "🕘 Prediction History",
            "🔍 Feature Explainability",
            "📄 PDF Reports",
            "📡 Model Monitoring",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### DATA CONTROLS")

    if "refresh_notice" not in st.session_state:
        st.session_state.refresh_notice = False

    if st.button(
        "🔄 Refresh Project Data",
        use_container_width=True,
        key="refresh_project_data"
    ):
        st.cache_data.clear()
        st.cache_resource.clear()

        st.session_state.batch_results = None

        st.toast("Project data refreshed successfully! ✅", icon="✅")

    if st.session_state.refresh_notice:
        st.success("Project data refreshed successfully!")
        st.session_state.refresh_notice = False


    st.caption("Python")
    st.caption("Scikit-learn")
    st.caption("XGBoost")
    st.caption("Pandas")
    st.caption("Streamlit")

    st.divider()

    st.caption(
        "CodeAlpha Internship\nTask 4 – Disease Prediction"
    )


# =========================================================
# 6. PAGE: DASHBOARD
# =========================================================

if page == "🏠 Dashboard":

    page_header(
        "Healthcare Intelligence Dashboard",
        "Dynamic overview of your trained machine learning models and datasets."
    )

    available_models = get_available_models()
    total_records = get_total_records()
    algorithm_count = get_total_algorithm_count()
    comparison = get_comparison()

    section("Live Platform Overview")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (
            "DISEASE MODULES",
            str(len(DISEASES)),
            "Configured datasets"
        ),
        (
            "TRAINED MODELS",
            str(len(available_models)),
            "Available disease models"
        ),
        (
            "TOTAL RECORDS",
            f"{total_records:,}",
            "Records from loaded datasets"
        ),
        (
            "ML ALGORITHMS",
            str(algorithm_count),
            "Algorithms in comparison report"
        )
    ]

    for col, (title, value, note) in zip(
        [c1, c2, c3, c4],
        metrics
    ):

        with col:

            st.markdown(
                f"""
                <div class="card">
                    <div class="card-title">{title}</div>
                    <div class="card-value">{value}</div>
                    <div class="card-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    section("Dataset Availability")

    dataset_columns = st.columns(3)

    for col, disease in zip(dataset_columns, DISEASES):

        with col:

            records = get_dataset_record_count(disease)
            model_available = disease in available_models

            st.markdown(
                f"""
                <div class="disease-card">
                    <div class="disease-icon">{ICONS[disease]}</div>
                    <div class="disease-name">{disease}</div>
                    <div class="disease-desc">
                        {DESCRIPTIONS[disease]}
                    </div>
                    <br>
                    <b>Records:</b> {records:,}<br>
                    <b>Model:</b> {"Available" if model_available else "Not found"}
                </div>
                """,
                unsafe_allow_html=True
            )

    section("Model Performance Comparison")

    if not comparison.empty:

        required = {"Disease", "Model", "F1 Score"}

        if required.issubset(comparison.columns):

            fig = px.bar(
                comparison,
                x="Disease",
                y="F1 Score",
                color="Model",
                barmode="group",
                title="F1 Score by Disease and Algorithm",
                template="plotly_dark"
            )

            st.plotly_chart(
                make_chart_dark(fig),
                use_container_width=True
            )

        else:
            st.info("The comparison report does not contain the expected columns.")

    else:

        st.info("No model comparison report found. Train your models first.")

    section("Recent Prediction Activity")

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df.tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Your prediction history will appear here after your first prediction.")

    st.warning(
        "Educational demonstration only. Model outputs are not medical diagnoses."
    )


# =========================================================
# 7. PAGE: DISEASE PREDICTION
# =========================================================

elif page == "🧠 Disease Prediction":

    page_header(
        "Interactive AI Classification",
        "Choose a dataset, enter feature values and run your trained model."
    )

    disease = st.selectbox(
        "Select Disease Module",
        DISEASES
    )

    bundle = load_model(disease)

    if bundle is None:

        st.error(
            "Model not found. Run python train_models.py first."
        )

    else:

        pipeline = bundle["pipeline"]
        features = bundle["features"]
        defaults = bundle["feature_defaults"]
        options = bundle["feature_options"]

        st.success(
            f"Active Model: {bundle['model_name']}"
        )

        st.caption(
            "Use synthetic demonstration values only. "
            "This model is not clinically validated."
        )

        input_values = {}

        with st.form("dynamic_prediction_form"):

            section("Enter Dataset Features")

            columns = st.columns(3)

            for index, feature in enumerate(features):

                with columns[index % 3]:

                    default = defaults[feature]

                    if feature in options:

                        choices = options[feature]

                        if not choices:

                            st.error(
                                f"No available options for {feature}"
                            )
                            continue

                        default_str = str(default)

                        selected_index = (
                            choices.index(default_str)
                            if default_str in choices else 0
                        )

                        input_values[feature] = st.selectbox(
                            feature,
                            choices,
                            index=selected_index,
                            key=f"input_{disease}_{feature}"
                        )

                    else:

                        try:
                            default_value = float(default)
                        except (ValueError, TypeError):
                            default_value = 0.0

                        input_values[feature] = st.number_input(
                            feature,
                            value=default_value,
                            step=(
                                1.0
                                if default_value.is_integer()
                                else 0.1
                            ),
                            key=f"input_{disease}_{feature}"
                        )

            submitted = st.form_submit_button(
                "⚡ RUN AI CLASSIFICATION",
                use_container_width=True
            )

        if submitted:

            try:

                input_df = pd.DataFrame(
                    [input_values],
                    columns=features
                )

                for feature in features:

                    if feature in options:

                        input_df[feature] = (
                            input_df[feature].astype(str)
                        )

                    else:

                        input_df[feature] = pd.to_numeric(
                            input_df[feature],
                            errors="raise"
                        )

                prediction = pipeline.predict(input_df)[0]

                score = get_prediction_score(
                    pipeline,
                    input_df
                )

                result_label = get_class_label(
                    disease,
                    prediction
                )

                st.divider()

                section("Classification Result")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        "Predicted Class",
                        result_label
                    )

                with result_col2:

                    if score is not None:

                        st.metric(
                            "Class 1 Model Score",
                            f"{score * 100:.2f}%"
                        )

                    else:

                        st.metric(
                            "Model Score",
                            "Not available"
                        )

                st.info(
                    "Prediction generated successfully using the selected "
                    "machine learning model and entered feature values."
                )

                st.write("**Selected disease:**", disease)
                st.write("**Algorithm:**", bundle["model_name"])

                # Store activity without storing input feature values.
                st.session_state.prediction_history.append({
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Disease": disease,
                    "Model": bundle["model_name"],
                    "Predicted Class": result_label
                })

                st.success("Prediction completed successfully.")

            except Exception as error:

                st.error(f"Prediction error: {error}")


# =========================================================
# 8. PAGE: BATCH ANALYSIS
# =========================================================

elif page == "📁 Batch Analysis":

    page_header(
        "Batch Data Intelligence",
        "Upload a synthetic or public benchmark CSV and classify multiple records."
    )

    disease = st.selectbox(
        "Select Disease Dataset",
        DISEASES,
        key="batch_disease"
    )

    bundle = load_model(disease)

    if bundle is None:
        st.error("Train the selected model first.")

    else:
        uploaded = st.file_uploader(
            "Upload your CSV file",
            type=["csv"],
            help="Your CSV must contain the model's required feature columns.",
            key="batch_csv_upload"
        )

        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)

                st.write("**Uploaded dataset preview**")
                st.dataframe(df.head(10), use_container_width=True)

                expected = bundle["features"]
                missing = [feature for feature in expected if feature not in df.columns]

                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                    st.session_state.batch_results = None

                elif df.empty:
                    st.warning("The uploaded CSV does not contain any records.")
                    st.session_state.batch_results = None

                else:
                    input_df = df[expected].copy()
                    feature_options = bundle.get("feature_options", {})
                    feature_defaults = bundle.get("feature_defaults", {})

                    # Convert values first, keeping blanks as missing values.
                    for feature in expected:
                        if feature in feature_options:
                            input_df[feature] = (
                                input_df[feature]
                                .replace(r"^\s*$", pd.NA, regex=True)
                                .replace(["nan", "None", "<NA>"], pd.NA)
                                .astype("string")
                            )
                        else:
                            input_df[feature] = pd.to_numeric(
                                input_df[feature], errors="coerce"
                            )

                    missing_count = int(input_df.isna().sum().sum())

                    if missing_count > 0:
                        st.warning(
                            f"{missing_count} missing or invalid values detected. "
                            "Training-set default values will be used to fill them."
                        )

                        for feature in expected:
                            default = feature_defaults.get(feature)

                            if feature in feature_options:
                                input_df[feature] = input_df[feature].fillna(str(default))
                            else:
                                try:
                                    numeric_default = float(default)
                                except (TypeError, ValueError):
                                    st.error(f"No valid numeric default is available for {feature}.")
                                    st.stop()

                                input_df[feature] = input_df[feature].fillna(numeric_default)

                    # A stable upload key prevents displaying an old report for a new file.
                    upload_signature = f"{disease}_{uploaded.name}_{uploaded.size}"
                    if st.session_state.get("batch_upload_signature") != upload_signature:
                        st.session_state.batch_results = None
                        st.session_state.batch_upload_signature = upload_signature

                    if input_df.isna().any().any():
                        st.error("Some values are still missing. Please check the uploaded CSV.")

                    elif st.button("⚡ PROCESS ALL RECORDS", use_container_width=True):
                        predictions = bundle["pipeline"].predict(input_df)
                        output = df.copy()
                        output["Predicted_Class"] = predictions
                        output["Predicted_Label"] = [
                            get_class_label(disease, value) for value in predictions
                        ]

                        if hasattr(bundle["pipeline"], "predict_proba"):
                            probabilities = bundle["pipeline"].predict_proba(input_df)
                            if probabilities.shape[1] > 1:
                                output["Class_1_Model_Score"] = probabilities[:, 1]

                        st.session_state.batch_results = output
                        st.success(f"Successfully classified {len(output)} records.")

                    # Show results only when they belong to the currently selected upload.
                    if st.session_state.batch_results is not None:
                        output = st.session_state.batch_results

                        st.subheader("Classification Results")
                        col1, col2 = st.columns(2)
                        col1.metric("Processed Records", len(output))
                        col2.metric("Predicted Classes", output["Predicted_Class"].nunique())

                        st.dataframe(output, use_container_width=True)
                        st.download_button(
                            "⬇️ Download Classification Report",
                            output.to_csv(index=False).encode("utf-8"),
                            "MediPredict_Batch_Report.csv",
                            "text/csv",
                            use_container_width=True
                        )

            except Exception as error:
                st.session_state.batch_results = None
                st.error(f"Batch processing error: {error}")


# =========================================================
# 9. PAGE: MODEL ANALYTICS
# =========================================================

elif page == "📊 Model Analytics":

    page_header(
        "Machine Learning Analytics",
        "Explore model performance using your saved training reports."
    )

    results = get_comparison()

    if results.empty:

        st.warning("No comparison report found. Train your models first.")

    else:

        disease_options = [
            d for d in DISEASES
            if d in results["Disease"].unique()
        ]

        if not disease_options:

            st.warning("No matching disease results were found.")

        else:

            disease = st.selectbox(
                "Select Disease",
                disease_options,
                key="analytics_disease"
            )

            selected = results[
                results["Disease"] == disease
            ].copy()

            section("Algorithm Comparison")

            st.dataframe(
                selected,
                use_container_width=True,
                hide_index=True
            )

            possible_metrics = [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC AUC"
            ]

            available_metrics = [
                metric for metric in possible_metrics
                if metric in selected.columns
            ]

            if available_metrics:

                metric = st.selectbox(
                    "Select Evaluation Metric",
                    available_metrics
                )

                fig = px.bar(
                    selected,
                    x="Model",
                    y=metric,
                    color="Model",
                    title=f"{metric} Comparison – {disease}",
                    template="plotly_dark",
                    range_y=[0, 1]
                )

                st.plotly_chart(
                    make_chart_dark(fig),
                    use_container_width=True
                )

            section("Training Evaluation Images")

            safe_name = disease.lower().replace(" ", "_")

            image_folder = os.path.join(
                REPORT_DIR,
                "plots",
                safe_name
            )

            images = []

            if os.path.isdir(image_folder):

                images.extend(
                    glob.glob(
                        os.path.join(image_folder, "*.png")
                    )
                )

            # Also support the older filename arrangement.
            images.extend(
                glob.glob(
                    os.path.join(
                        REPORT_DIR,
                        "plots",
                        f"*{safe_name}*.png"
                    )
                )
            )

            images = sorted(set(images))

            if images:

                image_columns = st.columns(2)

                for index, image_path in enumerate(images):

                    with image_columns[index % 2]:

                        st.image(
                            image_path,
                            caption=os.path.basename(image_path),
                            use_container_width=True
                        )

            else:

                st.info(
                    "No evaluation images found for this disease."
                )


# =========================================================
# 10. PAGE: DATASET EXPLORER
# =========================================================

elif page == "🗂️ Dataset Explorer":

    page_header(
        "Interactive Dataset Explorer",
        "Explore the actual dataset loaded by your project."
    )

    disease = st.selectbox(
        "Choose Dataset",
        DISEASES,
        key="explorer_disease"
    )

    try:

        df = prepare_target(
            disease,
            get_dataset(disease)
        )

        numeric_features = df.select_dtypes(
            include="number"
        ).columns.tolist()

        target = df.columns[-1]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Records", f"{len(df):,}")

        c2.metric("Total Columns", df.shape[1])

        c3.metric(
            "Numeric Features",
            len(numeric_features)
        )

        c4.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        section("Dataset Preview")

        rows = st.slider(
            "Number of preview rows",
            min_value=5,
            max_value=min(100, len(df)),
            value=min(20, len(df))
        )

        st.dataframe(
            df.head(rows),
            use_container_width=True
        )

        section("Feature Statistics")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        section("Target Class Distribution")

        counts = (
            df[target]
            .value_counts()
            .rename_axis("Class")
            .reset_index(name="Records")
        )

        fig = px.pie(
            counts,
            names="Class",
            values="Records",
            hole=0.55,
            title=f"{disease} Class Distribution",
            template="plotly_dark"
        )

        st.plotly_chart(
            make_chart_dark(fig),
            use_container_width=True
        )

        section("Interactive Feature Analysis")

        if len(numeric_features) >= 2:

            x_feature = st.selectbox(
                "Choose X-axis feature",
                numeric_features,
                index=0
            )

            y_feature = st.selectbox(
                "Choose Y-axis feature",
                numeric_features,
                index=1
            )

            fig = px.scatter(
                df,
                x=x_feature,
                y=y_feature,
                color=df[target].astype(str),
                title=f"{x_feature} vs {y_feature}",
                template="plotly_dark",
                opacity=0.7
            )

            st.plotly_chart(
                make_chart_dark(fig),
                use_container_width=True
            )

            section("Correlation Heatmap")

            correlation = df[numeric_features].corr()

            fig = px.imshow(
                correlation,
                text_auto=".2f",
                aspect="auto",
                title="Feature Correlation Matrix",
                color_continuous_scale="Teal"
            )

            st.plotly_chart(
                make_chart_dark(fig),
                use_container_width=True
            )

        else:

            st.info("Not enough numeric features for feature analysis.")

        st.download_button(
            "⬇️ Download Current Dataset",
            df.to_csv(index=False).encode("utf-8"),
            f"{disease.replace(' ', '_')}_dataset.csv",
            "text/csv"
        )

    except Exception as error:

        st.error(f"Dataset loading error: {error}")


# =========================================================
# 11. PAGE: PREDICTION HISTORY
# =========================================================

elif page == "🕘 Prediction History":

    page_header(
        "Prediction Activity History",
        "Review recent classifications completed during this session."
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        a, b = st.columns(2)

        a.metric(
            "Total Predictions",
            len(history_df)
        )

        b.metric(
            "Disease Modules Used",
            history_df["Disease"].nunique()
        )

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download History",
            history_df.to_csv(index=False).encode("utf-8"),
            "MediPredict_Prediction_History.csv",
            "text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []
            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Complete a prediction to see it here."
        )


# =========================================================
# 12. PAGE: ABOUT
# =========================================================

elif page == "ℹ️ About Project":

    page_header(
        "About MediPredict AI",
        "An interactive machine learning educational application."
    )

    section("Project Objective")

    st.write(
        "MediPredict AI demonstrates how supervised machine learning "
        "algorithms can classify structured public benchmark datasets."
    )

    section("New Interactive Features")

    st.markdown("""
    - Dynamic dashboard metrics
    - Interactive disease prediction
    - Session-based prediction history
    - Batch CSV classification
    - Downloadable prediction reports
    - Interactive dataset exploration
    - Feature correlation heatmap
    - Model evaluation comparison
    - Dataset and model refresh controls
    - Feature importance analysis
    - Downloadable PDF evaluation reports
    """)

    section("Machine Learning Algorithms")

    st.write(
        "Logistic Regression, Support Vector Machine, "
        "Random Forest and XGBoost."
    )

    section("Technologies")

    c1, c2, c3, c4 = st.columns(4)

    c1.info("Python")
    c2.info("Scikit-learn")
    c3.info("XGBoost")
    c4.info("Streamlit")

    section("Dataset Sources")

    st.markdown("""
    - [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart)
    - [Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)
    - [UCI Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer)
    """)

    st.warning(
        "MediPredict AI is an educational project. "
        "It is not clinically validated and must not be used "
        "for diagnosis or medical decisions."
    )
# =========================================================
# 13. PAGE: FEATURE EXPLAINABILITY
# =========================================================

elif page == "🔍 Feature Explainability":

    page_header(
        "AI Feature Explainability",
        "Explore which dataset features influence the trained model."
    )

    disease = st.selectbox(
        "Select Disease Dataset",
        DISEASES,
        key="explainability_disease"
    )

    bundle = load_model(disease)

    if bundle is None:
        st.error("The selected model could not be found.")

    else:
        st.success(
            f"Active Algorithm: {bundle['model_name']}"
        )

        st.info(
            "This page uses permutation importance. It measures how "
            "model performance changes when one feature is shuffled. "
            "It describes model behaviour, not medical importance."
        )

        if st.button(
            "🔍 ANALYZE FEATURE IMPORTANCE",
            use_container_width=True
        ):

            try:
                with st.spinner("Analyzing dataset features..."):

                    df = prepare_target(
                        disease,
                        get_dataset(disease)
                    )

                    features = bundle["features"]
                    target = df.columns[-1]

                    missing_features = [
                        feature for feature in features
                        if feature not in df.columns
                    ]

                    if missing_features:
                        st.error(
                            "Dataset is missing these model features: "
                            + ", ".join(missing_features)
                        )

                    else:
                        X = df[features].copy()
                        y = df[target].copy()

                        # Use a manageable sample for faster analysis.
                        if len(X) > 200:
                            X = X.sample(
                                n=200,
                                random_state=42
                            )
                            y = y.loc[X.index]

                        pipeline = bundle["pipeline"]

                        result = permutation_importance(
                            pipeline,
                            X,
                            y,
                            n_repeats=3,
                            random_state=42,
                            scoring="accuracy",
                            n_jobs=1
                        )

                        importance_df = pd.DataFrame({
                            "Feature": features,
                            "Importance": result.importances_mean,
                            "Variation": result.importances_std
                        })

                        importance_df = importance_df.sort_values(
                            "Importance",
                            ascending=False
                        )

                        st.session_state.feature_importance_result = (
                            importance_df
                        )

                        st.success(
                            "Feature analysis completed successfully."
                        )

            except Exception as error:
                st.error(
                    f"Feature analysis error: {error}"
                )

        importance_df = st.session_state.get(
            "feature_importance_result"
        )

        if importance_df is not None:

            st.subheader("Feature Importance Ranking")

            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )

            fig = px.bar(
                importance_df.head(15).sort_values(
                    "Importance",
                    ascending=True
                ),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Features by Permutation Importance",
                template="plotly_dark"
            )

            fig.update_layout(
                 title_font=dict(color="#FFFFFF", size=20),
                 font=dict(color="#FFFFFF", size=13),
                 xaxis=dict(
                 title="Permutation Importance",
                 title_font=dict(color="#FFFFFF"),
                 tickfont=dict(color="#FFFFFF"),
                  gridcolor="#34445e"
                 ),
                 yaxis=dict(
                 title="Features",
                 title_font=dict(color="#FFFFFF"),
                 tickfont=dict(color="#FFFFFF")
                 ),
                 plot_bgcolor="#14243b",
                 paper_bgcolor="#14243b"
           )

            st.plotly_chart(
               fig,  
             use_container_width=True
          )

            st.download_button(
                "⬇️ Download Feature Importance CSV",
                importance_df.to_csv(
                    index=False
                ).encode("utf-8"),
                f"{disease.replace(' ', '_')}_feature_importance.csv",
                "text/csv",
                use_container_width=True
            )


# =========================================================
# 14. PAGE: PDF REPORT GENERATOR
# =========================================================

elif page == "📄 PDF Reports":

    page_header(
        "MediPredict AI Report Center",
        "Generate a downloadable report from your saved model evaluation results."
    )

    comparison = get_comparison()

    if comparison.empty:

        st.warning(
            "No model comparison report was found. "
            "Please train your models first."
        )

    else:

        st.subheader("Report Preview")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.write(
            "The PDF includes the model comparison table "
            "and a summary of the available evaluation results."
        )

        if st.button(
            "📄 GENERATE PDF REPORT",
            use_container_width=True
        ):

            try:

                pdf_buffer = BytesIO()

                document = SimpleDocTemplate(
                    pdf_buffer,
                    pagesize=A4,
                    rightMargin=35,
                    leftMargin=35,
                    topMargin=40,
                    bottomMargin=40
                )

                styles = getSampleStyleSheet()

                story = []

                story.append(
                    Paragraph(
                        "MediPredict AI",
                        styles["Title"]
                    )
                )

                story.append(
                    Paragraph(
                        "Machine Learning Model Evaluation Report",
                        styles["Heading2"]
                    )
                )

                story.append(
                    Spacer(1, 15)
                )

                story.append(
                    Paragraph(
                        "Generated on: "
                        + datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        ),
                        styles["Normal"]
                    )
                )

                story.append(
                    Spacer(1, 15)
                )

                story.append(
                    Paragraph(
                        "Project Overview",
                        styles["Heading2"]
                    )
                )

                story.append(
                    Paragraph(
                        "This report summarizes the evaluation results "
                        "of machine learning models trained on public "
                        "benchmark datasets for an educational project.",
                        styles["BodyText"]
                    )
                )

                story.append(
                    Spacer(1, 15)
                )

                story.append(
                    Paragraph(
                        "Model Comparison",
                        styles["Heading2"]
                    )
                )

                report_df = comparison.copy()

                # Keep the report readable.
                report_df = report_df.fillna("")

                table_data = [
                    [str(column) for column in report_df.columns]
                ]

                for _, row in report_df.iterrows():
                    table_data.append([
                        str(value)[:35]
                        for value in row.tolist()
                    ])

                table = Table(
                    table_data,
                    repeatRows=1
                )

                table.setStyle(
                    TableStyle([
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, 0),
                            colors.HexColor("#123B50")
                        ),
                        (
                            "TEXTCOLOR",
                            (0, 0),
                            (-1, 0),
                            colors.white
                        ),
                        (
                            "GRID",
                            (0, 0),
                            (-1, -1),
                            0.5,
                            colors.grey
                        ),
                        (
                            "FONTSIZE",
                            (0, 0),
                            (-1, -1),
                            7
                        ),
                        (
                            "VALIGN",
                            (0, 0),
                            (-1, -1),
                            "MIDDLE"
                        ),
                        (
                            "ROWBACKGROUNDS",
                            (0, 1),
                            (-1, -1),
                            [
                                colors.white,
                                colors.HexColor("#EAF3F5")
                            ]
                        )
                    ])
                )

                story.append(table)

                story.append(
                    Spacer(1, 20)
                )

                story.append(
                    Paragraph(
                        "Important Notice",
                        styles["Heading2"]
                    )
                )

                story.append(
                    Paragraph(
                        "MediPredict AI is an educational machine "
                        "learning demonstration. Model outputs and "
                        "benchmark metrics are not medical diagnoses "
                        "or clinical recommendations.",
                        styles["BodyText"]
                    )
                )

                document.build(story)

                pdf_buffer.seek(0)

                st.session_state.generated_pdf = (
                    pdf_buffer.getvalue()
                )

                st.success(
                    "PDF report generated successfully!"
                )

            except Exception as error:

                st.error(
                    f"PDF generation error: {error}"
                )

        if st.session_state.get("generated_pdf"):

            st.download_button(
                "⬇️ DOWNLOAD MEDIPREDICT PDF REPORT",
                data=st.session_state.generated_pdf,
                file_name="MediPredict_AI_Model_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )    

# =========================================================
# 14.5 PAGE: MODEL MONITORING DASHBOARD
# =========================================================

elif page == "📡 Model Monitoring":

    page_header(
        "Model Monitoring Dashboard",
        "Monitor trained models, dataset availability and evaluation performance."
    )

    comparison = get_comparison()

    # -----------------------------------------------------
    # 1. MODEL AND DATASET STATUS
    # -----------------------------------------------------

    section("Live Model Status")

    available_models = get_available_models()
    total_records = get_total_records()

    total_saved_models = 0

    for disease_name in DISEASES:
        folder = os.path.join(
            MODEL_DIR,
            disease_name.lower().replace(" ", "_")
        )

        if os.path.isdir(folder):
            total_saved_models += len(
                glob.glob(os.path.join(folder, "*.joblib"))
            )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Disease Modules",
        len(DISEASES)
    )

    c2.metric(
        "Available Models",
        f"{len(available_models)} / {len(DISEASES)}"
    )

    c3.metric(
        "Saved Model Files",
        total_saved_models
    )

    c4.metric(
        "Dataset Records",
        f"{total_records:,}"
    )

    # -----------------------------------------------------
    # 2. DATASET AND MODEL AVAILABILITY
    # -----------------------------------------------------

    section("Dataset and Model Health")

    status_rows = []

    for disease_name in DISEASES:

        bundle = load_model(disease_name)
        records = get_dataset_record_count(disease_name)

        folder = os.path.join(
            MODEL_DIR,
            disease_name.lower().replace(" ", "_")
        )

        model_file = os.path.join(
            folder,
            "best_model.joblib"
        )

        model_status = (
            "Available" if bundle is not None else "Missing"
        )

        dataset_status = (
            "Available" if records > 0 else "Missing"
        )

        status_rows.append({
            "Disease": disease_name,
            "Dataset Records": records,
            "Dataset Status": dataset_status,
            "Best Model": model_status,
            "Model Algorithm": (
                bundle.get("model_name", "Unknown")
                if bundle else "Not available"
            ),
            "Model File": (
                "Found" if os.path.exists(model_file) else "Missing"
            )
        })

    status_df = pd.DataFrame(status_rows)

    st.dataframe(
        status_df,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # 3. MODEL PERFORMANCE MONITORING
    # -----------------------------------------------------

    section("Model Performance Overview")

    if not comparison.empty:

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC"
        ]

        available_columns = [
            metric for metric in metric_columns
            if metric in comparison.columns
        ]

        if available_columns:

            average_metrics = comparison[
                available_columns
            ].mean(numeric_only=True)

            metric_cols = st.columns(len(available_columns))

            for col, metric in zip(
                metric_cols,
                available_columns
            ):

                col.metric(
                    metric,
                    f"{average_metrics[metric] * 100:.2f}%"
                )

        else:

            st.info("No evaluation metrics are available.")

    else:

        st.warning(
            "No comparison report found. "
            "Please train your models first."
        )

    # -----------------------------------------------------
    # 4. DISEASE-WISE PERFORMANCE CHART
    # -----------------------------------------------------

    section("Disease-wise Algorithm Performance")

    if (
        not comparison.empty
        and {"Disease", "Model", "F1 Score"}.issubset(
            comparison.columns
        )
    ):

        selected_disease = st.selectbox(
            "Select Disease for Monitoring",
            DISEASES,
            key="monitoring_disease"
        )

        selected_results = comparison[
            comparison["Disease"] == selected_disease
        ].copy()

        if not selected_results.empty:

            fig = px.bar(
                selected_results,
                x="Model",
                y="F1 Score",
                color="Model",
                title=f"F1 Score Monitoring – {selected_disease}",
                template="plotly_dark",
                range_y=[0, 1],
                text_auto=".3f"
            )

            st.plotly_chart(
                make_chart_dark(fig),
                use_container_width=True
            )

            st.subheader("Detailed Evaluation Metrics")

            display_columns = [
                column for column in [
                    "Model",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1 Score",
                    "ROC AUC"
                ]
                if column in selected_results.columns
            ]

            st.dataframe(
                selected_results[display_columns],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No performance records found for this disease."
            )

    else:

        st.info(
            "The model comparison report does not contain "
            "the required columns."
        )

    # -----------------------------------------------------
    # 5. MODEL FILE MONITORING
    # -----------------------------------------------------

    section("Saved Model Files")

    for disease_name in DISEASES:

        folder = os.path.join(
            MODEL_DIR,
            disease_name.lower().replace(" ", "_")
        )

        model_files = (
            glob.glob(os.path.join(folder, "*.joblib"))
            if os.path.isdir(folder)
            else []
        )

        with st.expander(f"{disease_name} – Saved Files"):

            if model_files:

                for file_path in sorted(model_files):

                    st.write(
                        "✅ " + os.path.basename(file_path)
                    )

            else:

                st.warning("No saved model files found.")

    # -----------------------------------------------------
    # 6. MONITORING NOTICE
    # -----------------------------------------------------

    st.info(
        "Monitoring information is based on saved training "
        "reports and model files. Performance metrics are "
        "benchmark evaluation results, not live clinical "
        "performance measurements."
    )


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    MediPredict AI © 2026 |
    CodeAlpha Machine Learning Internship |
    Task 4 – Disease Prediction
    <br><br>
    Educational Use Only • Not a Medical Diagnostic System
</div>
""", unsafe_allow_html=True)
