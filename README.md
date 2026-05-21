# Customer Churn Prediction 📊

## Project Overview
A machine learning project to predict whether a telecom customer 
will churn or not using the IBM Telco Customer Churn dataset.

## Problem Statement
Customer churn is a major problem for telecom companies.
This project predicts which customers are likely to leave
so the business can take action early.

## Dataset
- Source: IBM Telco Customer Churn (Kaggle)
- Rows: 7032 customers
- Columns: 20 features

## Steps Followed
1. Exploratory Data Analysis (EDA)
2. Data Preprocessing & Encoding
3. Handling Class Imbalance with SMOTE
4. Model Training (Logistic Regression, Random Forest, XGBoost)
5. Model Evaluation (ROC-AUC, F1 Score)
6. Streamlit App Deployment

## Results
| Model | ROC-AUC | F1 Score |
|-------|---------|----------|
| Logistic Regression | 0.7436 | 0.6073 |
| Random Forest | 0.7283 | 0.5958 |
| XGBoost | 0.7308 | 0.5971 |

✅ Best Model: Logistic Regression (ROC-AUC: 0.7436)

## Key Insights
- Month to month customers churn the most
- New customers with low tenure churn more
- Higher monthly charges lead to more churn
- Electronic check payment users churn the most

## Tech Stack
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn (SMOTE)
- Streamlit

## How to Run
1. Clone the repo
2. Install requirements: pip install -r requirements.txt
3. Run the app: streamlit run app.py