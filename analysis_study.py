from pathlib import Path
from textwrap import dedent

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "train.csv"
OUTPUT_DIR = BASE_DIR / "analysis_outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_PATH = OUTPUT_DIR / "Titanic_Data_Analysis_Report.md"

RANDOM_STATE = 42
TARGET = "Survived"
MODEL_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
NUMERIC_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
CATEGORICAL_FEATURES = ["Sex", "Embarked", "AgeGroup", "FareBand"]


def ensure_output_dirs():
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)


def save_current_figure(name):
    path = FIGURE_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    return path


def load_data():
    return pd.read_csv(DATA_PATH)


def add_analysis_features(df):
    data = df.copy()
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
    data["AgeGroup"] = pd.cut(
        data["Age"],
        bins=[0, 12, 18, 35, 60, np.inf],
        labels=["Child", "Teen", "Young Adult", "Adult", "Senior"],
    )
    data["FareBand"] = pd.qcut(
        data["Fare"],
        q=4,
        labels=["Low", "Medium", "High", "Very High"],
        duplicates="drop",
    )
    return data


def missing_value_table(df):
    missing = df.isna().sum()
    return pd.DataFrame(
        {
            "missing_count": missing,
            "missing_percent": (missing / len(df) * 100).round(2),
        }
    ).query("missing_count > 0")


def outlier_summary(df):
    rows = []
    for column in ["Age", "Fare", "SibSp", "Parch", "FamilySize"]:
        values = df[column].dropna()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        rows.append(
            {
                "variable": column,
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "outlier_count": count,
            }
        )
    return pd.DataFrame(rows)


def survival_rate(df, column):
    return (
        df.groupby(column, observed=False)[TARGET]
        .agg(count="count", survival_rate="mean")
        .assign(survival_rate=lambda x: (x["survival_rate"] * 100).round(2))
        .reset_index()
    )


def create_eda_figures(df):
    sns.set_theme(style="whitegrid")
    figures = {}

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET, hue=TARGET, palette=["#c44e52", "#55a868"], legend=False)
    plt.xticks([0, 1], ["Did not survive", "Survived"])
    plt.xlabel("Outcome")
    plt.ylabel("Passenger count")
    plt.title("Overall Survival Count")
    figures["survival_count"] = save_current_figure("01_survival_count.png")

    for column, title, file_name in [
        ("Sex", "Survival Rate by Gender", "02_gender_survival.png"),
        ("Pclass", "Survival Rate by Passenger Class", "03_class_survival.png"),
        ("AgeGroup", "Survival Rate by Age Group", "04_age_group_survival.png"),
        ("Embarked", "Survival Rate by Embarkation Port", "05_embarked_survival.png"),
        ("FareBand", "Survival Rate by Fare Band", "06_fare_band_survival.png"),
    ]:
        rate = survival_rate(df, column)
        plt.figure(figsize=(7, 4))
        sns.barplot(data=rate, x=column, y="survival_rate", color="#4c72b0")
        plt.ylabel("Survival rate (%)")
        plt.xlabel(column)
        plt.ylim(0, 100)
        plt.title(title)
        figures[column] = save_current_figure(file_name)

    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="Age", hue=TARGET, bins=30, kde=True, palette=["#c44e52", "#55a868"])
    plt.title("Age Distribution by Survival Outcome")
    figures["age_distribution"] = save_current_figure("07_age_distribution.png")

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x=TARGET, y="Fare", hue=TARGET, palette=["#c44e52", "#55a868"], legend=False)
    plt.xticks([0, 1], ["Did not survive", "Survived"])
    plt.title("Fare Distribution by Survival Outcome")
    figures["fare_boxplot"] = save_current_figure("08_fare_boxplot.png")

    plt.figure(figsize=(7, 4))
    family_rate = survival_rate(df, "FamilySize")
    sns.lineplot(data=family_rate, x="FamilySize", y="survival_rate", marker="o")
    plt.ylabel("Survival rate (%)")
    plt.title("Survival Rate by Family Size")
    figures["family_size"] = save_current_figure("09_family_size_survival.png")

    corr_data = df.copy()
    corr_data["Sex"] = corr_data["Sex"].map({"female": 1, "male": 0})
    corr_data["Embarked"] = corr_data["Embarked"].map({"C": 0, "Q": 1, "S": 2})
    corr = corr_data[[TARGET, "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "FamilySize", "IsAlone"]].corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
    plt.title("Correlation Heatmap")
    figures["correlation"] = save_current_figure("10_correlation_heatmap.png")

    return figures, corr


def make_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def get_models():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    except Exception as exc:
        print(f"XGBoost skipped: {exc}")

    return models


def evaluate_models(df):
    model_df = add_analysis_features(df)
    x = model_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = model_df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    results = []
    fitted_models = {}
    plt.figure(figsize=(7, 5))

    for name, estimator in get_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        probabilities = pipeline.predict_proba(x_test)[:, 1]

        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions),
                "recall": recall_score(y_test, predictions),
                "f1_score": f1_score(y_test, predictions),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )
        fitted_models[name] = pipeline

        fpr, tpr, _ = roc_curve(y_test, probabilities)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, probabilities):.3f})")

        cm = confusion_matrix(y_test, predictions)
        display = ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"])
        display.plot(cmap="Blues", values_format="d")
        plt.title(f"Confusion Matrix: {name}")
        save_current_figure(f"confusion_matrix_{name.lower().replace(' ', '_')}.png")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    roc_path = save_current_figure("11_model_roc_curves.png")

    result_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    result_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_model_name = result_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    permutation = permutation_importance(
        best_model,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": x_test.columns,
            "importance_mean": permutation.importances_mean,
            "importance_std": permutation.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance.head(12), x="importance_mean", y="feature", color="#4c72b0")
    plt.xlabel("Mean ROC-AUC decrease after permutation")
    plt.ylabel("Feature")
    plt.title(f"Permutation Feature Importance: {best_model_name}")
    importance_path = save_current_figure("12_feature_importance.png")

    joblib.dump(best_model, OUTPUT_DIR / "best_survival_model.pkl")
    return result_df, best_model_name, roc_path, importance, importance_path


def markdown_table(df, max_rows=None):
    table = df.copy()
    if max_rows:
        table = table.head(max_rows)
    table = table.fillna("")
    headers = [str(column) for column in table.columns]
    rows = [[str(value) for value in row] for row in table.to_numpy()]
    separator = ["---"] * len(headers)

    def render_row(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join([render_row(headers), render_row(separator), *[render_row(row) for row in rows]])


def write_report(df, clean_df, figures, corr, model_results, best_model, importance, importance_path, roc_path):
    missing = missing_value_table(df)
    outliers = outlier_summary(clean_df)
    describe = clean_df[["Age", "Fare", "SibSp", "Parch", "FamilySize"]].describe().round(2)
    survival_tables = {
        "Gender": survival_rate(clean_df, "Sex"),
        "Passenger class": survival_rate(clean_df, "Pclass"),
        "Age group": survival_rate(clean_df, "AgeGroup"),
        "Fare band": survival_rate(clean_df, "FareBand"),
        "Family size": survival_rate(clean_df, "FamilySize"),
        "Embarkation port": survival_rate(clean_df, "Embarked"),
    }
    overall_survival = clean_df[TARGET].mean() * 100
    strongest_corr = (
        corr[TARGET]
        .drop(TARGET)
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(3)
        .reset_index()
        .rename(columns={"index": "feature", TARGET: "correlation_with_survival"})
    )

    report = f"""# Titanic Passenger Survival Data Analysis Study

## Introduction And Background

The RMS Titanic sank in the North Atlantic Ocean on 15 April 1912 after striking an
iceberg during its maiden voyage from Southampton to New York City. More than
1,500 people died, making the disaster one of the most studied maritime tragedies.
Because passenger records include demographic, ticket, cabin, fare, and travel
details, the Titanic dataset is useful for studying how social position, gender,
age, family structure, and boarding location related to survival.

## Research Objectives And Problem Statement

This study investigates which passenger characteristics were most associated with
survival and builds machine learning models to predict survival status.

Objectives:

- Describe the Titanic passenger dataset and its variables.
- Clean and preprocess missing, categorical, and derived fields.
- Explore survival patterns by gender, age, class, fare, family size, and port.
- Assess correlations and feature importance.
- Compare Logistic Regression, Decision Tree, Random Forest, and XGBoost models.
- Interpret the strongest survival factors and limitations.

Problem statement: given a passenger profile, can survival be predicted accurately,
and which variables explain the prediction most strongly?

## Dataset Description

Source file: `Data/train.csv`

Rows: {len(df)}

Columns: {len(df.columns)}

Target variable: `Survived` where `0` means did not survive and `1` means survived.
Overall survival rate in this dataset: {overall_survival:.2f}%.

Available variables:

- `PassengerId`: unique passenger identifier.
- `Survived`: survival outcome.
- `Pclass`: ticket class; 1 = first, 2 = second, 3 = third.
- `Name`: passenger name and title.
- `Sex`: passenger sex.
- `Age`: passenger age in years.
- `SibSp`: number of siblings or spouses aboard.
- `Parch`: number of parents or children aboard.
- `Ticket`: ticket number.
- `Fare`: ticket fare paid.
- `Cabin`: cabin number.
- `Embarked`: boarding port; C = Cherbourg, Q = Queenstown, S = Southampton.

Derived variables used in analysis:

- `FamilySize`: `SibSp + Parch + 1`.
- `IsAlone`: whether the passenger travelled without listed family.
- `AgeGroup`: child, teen, young adult, adult, or senior.
- `FareBand`: quartile-based fare category.

## Data Cleaning And Preprocessing

Missing values:

{markdown_table(missing.reset_index().rename(columns={"index": "variable"}))}

Preprocessing steps:

- Filled missing `Age` with the median age for modeling.
- Filled missing `Fare` with the median fare.
- Filled missing `Embarked` with the most frequent port.
- Retained `Cabin` for descriptive discussion but excluded it from baseline models
  because it is missing for most passengers.
- Encoded categorical fields using one-hot encoding inside model pipelines.
- Standardized numeric variables for Logistic Regression.
- Created `FamilySize`, `IsAlone`, `AgeGroup`, and `FareBand`.
- Detected outliers using the 1.5 IQR rule. Fare had legitimate high-end values,
  so outliers were kept rather than removed.

Outlier summary:

{markdown_table(outliers)}

## Descriptive Statistics

{markdown_table(describe.reset_index().rename(columns={"index": "statistic"}))}

## Exploratory Data Analysis

![Overall survival count](figures/{figures["survival_count"].name})

![Survival by gender](figures/{figures["Sex"].name})

![Survival by passenger class](figures/{figures["Pclass"].name})

![Survival by age group](figures/{figures["AgeGroup"].name})

![Age distribution](figures/{figures["age_distribution"].name})

![Fare boxplot](figures/{figures["fare_boxplot"].name})

![Family size survival](figures/{figures["family_size"].name})

![Embarkation survival](figures/{figures["Embarked"].name})

## Survival Rate Analysis

"""

    for title, table in survival_tables.items():
        report += f"### {title}\n\n{markdown_table(table)}\n\n"

    report += f"""## Correlation Analysis

Correlation was calculated after simple numeric encoding of selected fields.
Correlation does not prove causation, but it gives a useful first view of linear
relationships with survival.

{markdown_table(strongest_corr)}

![Correlation heatmap](figures/{figures["correlation"].name})

## Predictive Modeling

Models were trained with an 80/20 stratified train-test split. Pipelines handled
median imputation for numeric values, most-frequent imputation for categorical
values, one-hot encoding, and scaling where appropriate.

Models developed:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Model Evaluation

{markdown_table(model_results.round(4))}

![ROC curve comparison](figures/{roc_path.name})

Confusion matrix figures are saved in `analysis_outputs/figures/` for each model.

Best model by ROC-AUC: **{best_model}**.

## Feature Importance Assessment

Permutation importance was calculated on the best model using ROC-AUC as the
scoring metric.

{markdown_table(importance.round(4), max_rows=12)}

![Feature importance](figures/{importance_path.name})

## Model Comparison And Interpretation

The best-performing model achieved the strongest balance of discrimination and
classification metrics on the holdout set. Tree-based models are useful here
because survival relationships are not purely linear: gender, class, fare, and
family size interact in ways that simple linear coefficients may not fully capture.
Logistic Regression remains valuable as an interpretable baseline, while Random
Forest and XGBoost usually capture richer nonlinear patterns.

## Key Findings And Insights

- Gender was one of the strongest survival factors; female passengers had much
  higher survival rates than male passengers.
- Passenger class mattered strongly. First-class passengers survived at higher
  rates than second- and third-class passengers.
- Fare was positively associated with survival, largely because fare reflected
  ticket class and access to better ship locations.
- Children and younger passengers generally had better outcomes than older adult
  groups, though age alone was weaker than gender and class.
- Family size showed a nonlinear relationship. Travelling alone was often worse
  than travelling with a small family, but very large family groups had lower
  survival rates.
- Embarkation port showed survival differences, partly because port is associated
  with passenger class and fare distribution.
- Cabin information may be valuable but is too incomplete for a simple baseline
  model without careful feature engineering.

## Conclusions

Passenger survival on the Titanic was influenced most by gender, passenger class,
fare, and family structure. The data supports the historical account that social
priority and rescue norms shaped survival chances. Predictive models can estimate
survival with useful accuracy, but the result should be interpreted as a pattern
in a historical dataset rather than a complete causal explanation.

## Limitations

- The dataset is incomplete, especially for `Cabin` and `Age`.
- Some variables are proxies for social status and ship location rather than
  direct causal mechanisms.
- The dataset contains only recorded passengers and may not represent every
  person aboard equally.
- Results depend on the chosen preprocessing, train-test split, and model
  hyperparameters.
- More detailed cabin deck, lifeboat assignment, crew/passenger distinction, and
  title extraction could improve interpretation.

## Recommendations For Future Research

- Engineer title, surname group, deck, and ticket-group features.
- Compare cross-validated model performance instead of relying on one train-test
  split.
- Tune Random Forest and XGBoost hyperparameters with grid or Bayesian search.
- Use SHAP values for more detailed local and global model interpretation.
- Study interaction effects, especially gender by class and age by family size.

## Generated Artifacts

- Report: `analysis_outputs/Titanic_Data_Analysis_Report.md`
- Model comparison: `analysis_outputs/model_comparison.csv`
- Feature importance: `analysis_outputs/feature_importance.csv`
- Best model: `analysis_outputs/best_survival_model.pkl`
- Figures: `analysis_outputs/figures/`
"""
    REPORT_PATH.write_text(dedent(report), encoding="utf-8")


def main():
    ensure_output_dirs()
    df = load_data()
    clean_df = add_analysis_features(df)
    figures, corr = create_eda_figures(clean_df)
    model_results, best_model, roc_path, importance, importance_path = evaluate_models(df)
    write_report(df, clean_df, figures, corr, model_results, best_model, importance, importance_path, roc_path)
    print(f"Wrote report to {REPORT_PATH}")
    print(model_results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
