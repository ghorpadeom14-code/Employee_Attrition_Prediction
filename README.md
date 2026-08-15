# Employee Attrition Prediction using Logistic Regression

A machine learning project that predicts whether an employee is likely to leave (attrition) or stay, based on HR data from the IBM HR Analytics Employee Attrition dataset (Kaggle). Built as a college-level Data Science project to demonstrate an end-to-end ML workflow: data cleaning, exploratory data analysis, model training, evaluation, and business interpretation.

## Project Objective

Employee attrition is costly for organizations — every employee who leaves means lost productivity, recruiting costs, and training time for a replacement. This project builds a Logistic Regression model that uses historical employee data (satisfaction, income, overtime, tenure, etc.) to predict attrition risk, so HR teams could, in principle, identify at-risk employees early and intervene.

## Dataset

- **Source:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Kaggle)
- **File:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`
- **Size:** 1,470 employee records, 35 original columns
- **Target variable:** `Attrition` (Yes/No) — 1,233 stayed, 237 left (imbalanced dataset)

## Tech Stack

- Python
- Jupyter Notebook
- Pandas, NumPy — data handling
- Matplotlib, Seaborn — visualization
- Scikit-learn — Logistic Regression, preprocessing, evaluation

## Project Workflow

### 1. Data Cleaning & Preprocessing
- Removed constant/non-informative columns: `EmployeeCount`, `EmployeeNumber`, `Over18`, `StandardHours`
- Checked for missing values (none found) and duplicates (none found)
- Encoded categorical variables using one-hot encoding (`pd.get_dummies`, `drop_first=True`)
- Split into features (`X`, 44 columns) and target (`y` — `Attrition`)
- Scaled features using `StandardScaler`

### 2. Exploratory Data Analysis

**Attrition Distribution**

![Attrition Distribution](images/attrition_distribution.png)

Most employees stayed with the company, while a smaller percentage left — confirming the dataset is imbalanced, with attrition occurring less frequently than retention.

**Overtime vs Attrition**

![Overtime vs Attrition](images/overtime_vs_attrition.png)

Employees who work overtime show a noticeably higher attrition rate than those who do not — one of the strongest behavioral signals in the dataset.

**Job Satisfaction Distribution**

![Job Satisfaction Distribution](images/job_satisfaction_distribution.png)

Employees are distributed across different satisfaction levels; job satisfaction is explored further as a predictor during modeling.

**Monthly Income Distribution**

![Monthly Income Distribution](images/monthly_income_distribution.png)

Most employees fall into the lower and middle income ranges, with relatively few employees earning very high salaries.

**Age Distribution**

![Age Distribution](images/age_distribution.png)

**Correlation Heatmap**

![Correlation Heatmap](images/correlation_heatmap.png)

Most features show weak pairwise correlation, indicating that no single feature alone determines attrition — supporting the use of a multivariate model like Logistic Regression.

### 3. Model Training

- Algorithm: **Logistic Regression** (`scikit-learn`)
- Train/test split: 80/20 (`X_train`: 1,176 rows, `X_test`: 294 rows)
- Features scaled with `StandardScaler` before training
- Used `class_weight="balanced"` to address class imbalance and improve recall on the minority class (employees who actually left)

### 4. Model Evaluation

| Metric | Score |
|---|---|
| Accuracy | 0.75 |
| Precision | 0.35 |
| Recall | 0.62 |
| F1-score | 0.44 |
| ROC-AUC | 0.80 |

**Why recall was prioritized over precision:** in attrition prediction, failing to identify an employee who is actually going to leave (a false negative) is more costly than flagging someone who ends up staying (a false positive) — a missed at-risk employee means losing them with no chance to intervene, while a false alarm just costs HR a low-stakes check-in. The model was tuned toward better recall for this reason, accepting a lower precision as a deliberate tradeoff. The ROC-AUC of 0.80 indicates the model has good overall ability to distinguish employees who will leave from those who will stay, independent of the classification threshold.

### 5. Business Insights

Logistic Regression coefficients were extracted to identify which features most influence attrition risk.

![Feature Importance](images/feature_importance.png)

**Top factors increasing attrition risk:**
- Working overtime
- Frequent business travel
- Certain job roles (e.g. Laboratory Technician, Sales Representative)
- Longer time since last promotion
- Higher number of companies previously worked at

**Top factors associated with retention:**
- More total working years (overall experience)
- Longer relationship with current manager
- Higher environment and job satisfaction
- Certain education fields (e.g. Life Sciences, Medical)

These align with real-world HR intuition: overtime and travel fatigue, stagnant career growth, and low satisfaction are common drivers of turnover, while tenure and manager relationships support retention.

### 6. Final Prediction Demo

An interactive `predict_attrition()` function was built to test the model on new, hypothetical employees. Given an employee's details (age, income, overtime status, satisfaction levels, etc.), the function returns a prediction (Likely to Stay / Likely to Leave) and a probability score.

**Example results:**

| Profile | Prediction | Attrition Probability |
|---|---|---|
| High-risk (frequent travel, overtime, single, low satisfaction) | Likely to LEAVE | 98.77% |
| Low-risk (long tenure, no overtime, married, high satisfaction) | Likely to STAY | 0.19% |

This confirms the model responds logically to the same business factors identified above.

## Project Structure

```
Employee_Attrition_Prediction/
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── notebooks/
│   └── Employee_Attrition_Prediction.ipynb
│
├── images/
│   └── graphs and visualizations
│
├── README.md
│
├── requirements.txt
│
└── .gitignore
```

## How to Run

1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Open `notebooks/Employee_Attrition_Prediction.ipynb` in Jupyter Notebook
4. Run all cells in order

## Limitations

- The dataset is imbalanced (only 16% attrition cases), which limits precision even after balancing techniques
- A single Logistic Regression model was used by design (project scope); more complex models (Random Forest, XGBoost) could likely improve performance
- The dataset is a static, single-company snapshot — it does not capture attrition trends over time

## Future Improvements

- Try ensemble models (Random Forest, Gradient Boosting) for comparison
- Perform hyperparameter tuning and threshold optimization
- Add cross-validation for more robust performance estimates
- Deploy as a simple web app (Streamlit/Flask) for live HR use

## Author

**Om S. Ghorpade**
Built as a college Data Science Engineering project for academic demonstration and portfolio purposes.
