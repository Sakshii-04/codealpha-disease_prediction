# MediPredict AI – Disease Prediction System

An interactive machine learning application that predicts the likelihood of three diseases using medical data. Built with Python, Streamlit, Scikit-learn and XGBoost.

## 📌 Project Overview

MediPredict AI is an educational machine learning project developed as part of the CodeAlpha Internship – Task 4: Disease Prediction from Medical Data.

The application uses machine learning algorithms to analyze medical input features and generate prediction results for:

- Heart Disease
- Diabetes
- Breast Cancer

It provides an interactive dashboard where users can explore datasets, compare machine learning models, generate predictions and view model performance.

## 🎯 Project Objectives

- Develop machine learning models for disease prediction.
- Compare different classification algorithms.
- Build an interactive Streamlit dashboard.
- Analyze model performance using evaluation metrics.
- Provide batch prediction through CSV uploads.
- Generate downloadable PDF prediction reports.
- Explore feature importance and model performance.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Interactive web application |
| Scikit-learn | Machine learning |
| XGBoost | Gradient boosting algorithm |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model saving and loading |

## 🤖 Machine Learning Algorithms

The project uses the following classification algorithms:

1. Logistic Regression
2. Support Vector Machine (SVM)
3. Random Forest
4. XGBoost

The models are evaluated and compared using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix

## ✨ Key Features

- **Interactive Dashboard:** Displays project information and model statistics.
- **Disease Prediction:** Predicts Heart Disease, Diabetes and Breast Cancer using trained models.
- **Batch Analysis:** Upload CSV files to process multiple records.
- **Model Analytics:** Compares model performance using evaluation metrics and charts.
- **Dataset Explorer:** Displays dataset records, features and statistical information.
- **Prediction History:** Maintains previous prediction records.
- **Feature Explainability:** Visualizes important features influencing model predictions.
- **PDF Reports:** Generates downloadable prediction reports.
- **Model Monitoring:** Displays model availability, dataset information and performance metrics.

## 📸 Application Screenshots

### 1. Dashboard

![Dashboard](screenshots/dashboard.png)

### 2. Disease Prediction

**Heart Disease Prediction**

![Heart Disease Prediction](screenshots/heart_disease_prediction.png)

**Diabetes Prediction**

![Diabetes Prediction](screenshots/diabetes_prediction.png)

**Breast Cancer Prediction**

![Breast Cancer Prediction](screenshots/breast_cancer_prediction.png)

### 3. Batch Analysis

![Batch Analysis](screenshots/batch_analysis.png)

### 4. Model Analytics

**Model Performance Metrics**

![Model Performance Metrics](screenshots/model_performance_metrics.png)

**Model Comparison**

![Model Comparison](screenshots/model_comparison.png)

**Model Training**

![Model Training](screenshots/model_training.png)

### 5. Feature Explainability

![Feature Explainability](screenshots/feature_explainability.png)

### 6. Prediction History

![Prediction History](screenshots/prediction_history.png)

### 7. PDF Reports

![PDF Reports](screenshots/pdf_report.png)

### 8. Model Monitoring

![Model Monitoring](screenshots/model_monitor_dash.png)

## 📂 Project Structure

```text
Disease_Prediction/
│
├── app.py
├── train_models.py
├── data_loader.py
├── requirements.txt
│
├── data/
│
├── models/
│
├── reports/
│
└── screenshots/
    ├── dashboard.png
    ├── heart_disease_prediction.png
    ├── diabetes_prediction.png
    ├── breast_cancer_prediction.png
    ├── batch_analysis.png
    ├── model_comparison.png
    ├── model_performance_metrics.png
    ├── model_training.png
    ├── feature_explainability.png
    ├── prediction_history.png
    ├── pdf_report.png
    └── model_monitor_dashboard.png
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sakshii-04/codealpha-disease_prediction.git
```

### Step 2: Open the Project Folder

```bash
cd Disease_Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your web browser.

### Model Training

To train the machine learning models again, run:

```bash
python train_models.py
```

Ensure the required datasets are available in the expected data folder before training.

## 📊 Model Evaluation

The application evaluates trained classification models using standard machine learning evaluation metrics.

The Model Analytics section provides model comparisons and performance visualizations for the three disease prediction modules.

Actual performance depends on the dataset, preprocessing and evaluation method.

## 🔮 Future Scope

- Integrate additional disease prediction modules.
- Improve model performance through hyperparameter tuning.
- Add more advanced explainable AI techniques.
- Develop a secure database for prediction history.
- Improve dashboard visualization.
- Explore integration with healthcare data systems.

## 🎓 Internship Information

**Organization:** CodeAlpha

**Project:** Disease Prediction from Medical Data

**Task:** Task 4

**Project Name:** MediPredict AI

## ⚠️ Disclaimer

MediPredict AI is developed strictly for educational and machine learning demonstration purposes.

It is not a medically validated diagnostic system. Its predictions must not be used for medical diagnosis, treatment decisions or replacing advice from qualified healthcare professionals.

## 👩‍💻 Author

Developed as part of the CodeAlpha Internship Program.