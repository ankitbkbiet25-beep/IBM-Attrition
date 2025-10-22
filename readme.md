
# IBM Employee Attrition Prediction & Explainable Retention Strategy

## Project Overview: From Prediction to Retention Strategy

This project delivers a **high-accuracy predictive model** to identify employees at risk of attrition, transforming raw HR data into **proactive retention strategies**. It goes beyond simple prediction by integrating **Explainable AI (SHAP)** to uncover the *causal factors* driving employee turnover.

This system empowers HR departments to intervene precisely where the risk is highest and to address the specific issues contributing to flight risk.

## Technology Stack & Model Architecture

| Component | Tool / Model | Rationale & Function |
| :--- | :--- | :--- |
| **Prediction Core** | **XGBoost Classifier** | Chosen for its superior predictive performance on imbalanced classification tasks. |
| **Explainability** | **SHAP (SHapley Additive Explanations)** | Provides local and global feature importance, translating model output into **actionable HR insights**. |
| **Data Handling** | **SMOTE (Resampling)** | Addressed severe class imbalance (Attrition vs. Non-Attrition) to prevent bias and ensure robust prediction of the minority class. |
| **Deployment** | **Streamlit** | Interactive dashboard (`main.py`) for real-time risk assessment of new or existing employee data. |

## Key Deliverables & Workflow

Your project successfully navigated the full Data Science lifecycle, documented meticulously in the notebooks:

### Phase 1: Data Acquisition & EDA
* **Notebook:** `notebooks/raw_plan.ipynb`
* **Focus:** Initial data cleaning, handling missing values, feature creation, and statistical analysis of demographic and job-related factors linked to attrition.

### Phase 2: Model Training & Optimization
* **Notebook:** `notebooks/xgb_model_evaluation.ipynb`
* **Focus:** Implementing the SMOTE technique, feature selection, and rigorous training/tuning of the final XGBoost Classifier.

### Phase 3: Explainable AI & Deployment (The Value-Add)
* **Notebook:** `notebooks/xgb_model_evaluation.ipynb`
* **Focus:** Calculating and visualizing **SHAP values** to determine which features (e.g., Job Role, Salary, Years at Company) most influence the attrition risk.
* **Deployment:** `main.py` utilizes the final, saved pipeline (`Final_xgb_pipeline.pkl`) for dashboard functionality.

---

## Repository Structure

The files are organized into logical groups for clear separation of code, data, and derived assets.

```

IBM/
├── main.py                           \<-- Streamlit Dashboard (Live Prediction Tool)
├── ibm\_dataset.csv                   \<-- Raw Dataset
├── notebooks/
│   ├── raw\_plan.ipynb                \<-- EDA and Initial Processing
│   └── xgb\_model\_evaluation.ipynb    \<-- Model Training, Evaluation, and SHAP Analysis
├── model\_resources/
│   └── Final\_xgb\_pipeline.pkl        \<-- Final Saved Model and Preprocessing Pipeline
├── Excel Dashboard/
│   └── ibm.csv.xlsx                  \<-- Related BI/Dashboard Report (Non-Code Asset)
├── [SHAP Plots]                      \<-- SHAP visual outputs (e.g., xgb\_summary\_plot.png)
└── README.md                         \<-- This documentation

````

## How to Run the Prediction Dashboard

1.  **Dependencies:** Ensure all required libraries (`streamlit`, `pandas`, `xgboost`, `shap`, `joblib`, etc.) are installed.
2.  **Execution:** Navigate to the `IBM` directory in your terminal and run:
    ```bash
    streamlit run main.py
    ```