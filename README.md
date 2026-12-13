# Employee Attrition Analysis & Prediction

**Author:** Animesh Vijay Singh

An end-to-end exploratory data analysis (EDA) and machine learning classification project to understand key drivers of employee attrition and predict which employees are at risk of leaving, using the IBM HR Analytics Employee Attrition dataset.

---

## Project Structure

```text
.
├── analysis .ipynb                       # Full data cleaning, EDA, modeling, evaluation & insights
├── WA_Fn-UseC_-HR-Employee-Attrition.csv # IBM HR Analytics dataset (1,470 rows, 35 columns)
├── summary.pdf                           # Executive summary report
├── Charts/
│   ├── Chart1.png                        # Attrition rate by Department and Job Role
│   ├── Chart2.png                        # Monthly Income distribution (Stay vs. Leave)
│   ├── Chart3.png                        # Confusion Matrix for Gradient Boosting Classifier
│   ├── Chart4.png                        # Top 10 Feature Importances (Gradient Boosting)
│   └── Chart5.png                        # ROC Curve comparison across all 3 models
└── README.md
```

---

## Workflow Overview

1. **Data Loading & Exploration**
   - Loaded `WA_Fn-UseC_-HR-Employee-Attrition.csv` (1,470 employee records, 35 features).
   - Identified class imbalance in the target variable `Attrition` (`Yes` / `No`).
2. **Data Cleaning & Preprocessing**
   - Checked for missing/null values.
   - Dropped non-informative/constant columns (`EmployeeNumber`, `Over18`, `StandardHours`, `EmployeeCount`).
   - Encoded `Attrition` to binary (`1` = Yes, `0` = No) and one-hot encoded categorical features (`pd.get_dummies(..., drop_first=True)`).
   - Standardized numerical features using `StandardScaler`.
3. **Exploratory Data Analysis (EDA)**
   - Analyzed attrition across `Department`, `JobRole`, `MonthlyIncome`, `WorkLifeBalance`, and `YearsAtCompany`.
4. **Model Building & Evaluation**
   - Split data into 80% training and 20% testing sets (`random_state=42`).
   - Trained and compared three classifiers with class-imbalance handling (`class_weight='balanced'` / `compute_sample_weight`):
     - **Logistic Regression**
     - **Random Forest Classifier**
     - **Gradient Boosting Classifier** *(Best Model)*
   - Evaluated using **Precision**, **Recall**, **F1 Score**, **ROC-AUC**, and **Confusion Matrix** (prioritizing Recall and F1 over raw Accuracy due to class imbalance).
   - Best model (**Gradient Boosting Classifier**) achieved **58.97% Recall**, **52.22% F1 Score**, and **74.38% ROC-AUC**.

---

## Key Business Insights & Recommendations

- **Top Attrition Drivers:** Working **Overtime** is the strongest predictor of attrition, followed by **lower monthly income** (under ~6,000) and **low/no stock options**.
- **High-Risk Segments:**
  - **Sales** has the highest department attrition rate (~20%).
  - **Sales Representative** is the most affected role (~40% attrition), followed by **Laboratory Technician** (~24%) and **Human Resources** (~23%).
  - Employees with poor **Work-Life Balance** (rating `1`) and **early-tenure employees** (2–3 years at the company) leave at higher rates.
- **Recommendations:**
  1. Review overtime policies and workload distribution, especially for Sales Representatives.
  2. Expand stock option grants, particularly for newer employees, to improve long-term retention.
  3. Use model predictions as an early-warning signal to initiate retention conversations rather than as an automated decision tool.

---

## Tech Stack

- **Python**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Machine Learning**: `scikit-learn` (`StandardScaler`, `train_test_split`, `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, `compute_sample_weight`, evaluation metrics)
- **Environment**: Jupyter Notebook

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/AnimeshS-code/EmployeeAttrition_AnimeshVijaySingh.git
   cd EmployeeAttrition_AnimeshVijaySingh
   ```
2. Install required Python packages:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Launch Jupyter and open `analysis .ipynb`:
   ```bash
   jupyter notebook "analysis .ipynb"
   ```
