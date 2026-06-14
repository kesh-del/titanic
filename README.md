# Titanic Survival Analysis Study

This repository contains a full data analysis study of the Titanic passenger
dataset. The study investigates which passenger characteristics influenced
survival and compares multiple machine learning models for predicting survival.

## Project Overview

The analysis covers:

- Background of the Titanic disaster
- Research objectives and problem statement
- Dataset description and variable explanation
- Data cleaning and preprocessing
- Missing value and outlier analysis
- Exploratory Data Analysis with visualizations
- Survival analysis by gender, age, passenger class, fare, family size, and port
- Correlation analysis
- Feature importance assessment
- Predictive modeling with Logistic Regression, Decision Tree, Random Forest, and XGBoost
- Model evaluation with accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices
- Final findings, limitations, and future research recommendations

## Key Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8101 | 0.7869 | 0.6957 | 0.7385 | 0.8563 |
| XGBoost | 0.7933 | 0.7963 | 0.6232 | 0.6992 | 0.8368 |
| Random Forest | 0.8101 | 0.7966 | 0.6812 | 0.7344 | 0.8342 |
| Decision Tree | 0.7654 | 0.7547 | 0.5797 | 0.6557 | 0.8065 |

Best model by ROC-AUC: **Logistic Regression**.

## Main Findings

- Gender was one of the strongest survival factors, with female passengers
  surviving at much higher rates than male passengers.
- Passenger class strongly influenced survival; first-class passengers had better
  outcomes than second- and third-class passengers.
- Fare was positively associated with survival and reflected class-related access.
- Family size had a nonlinear effect: small families often had better outcomes,
  while passengers travelling alone or in very large groups had lower survival.
- Age mattered, especially for children, but was less influential than gender and
  class.
- Embarkation port showed survival differences partly because it was associated
  with class and fare.

## Repository Structure

```text
.
├── analysis_study.py
├── analysis_requirements.txt
├── analysis_outputs/
│   ├── Titanic_Data_Analysis_Report.md
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── best_survival_model.pkl
│   └── figures/
└── Titanic_Survival_study/
```

## How To Run

Install the analysis dependencies:

```bash
pip install -r analysis_requirements.txt
```

Run the full study:

```bash
python analysis_study.py
```

The script regenerates the report, plots, model comparison table, feature
importance table, and saved best model inside `analysis_outputs/`.

## Main Report

Read the full generated report here:

```text
analysis_outputs/Titanic_Data_Analysis_Report.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

