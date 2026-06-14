# Titanic Passenger Survival Data Analysis Study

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

Rows: 891

Columns: 12

Target variable: `Survived` where `0` means did not survive and `1` means survived.
Overall survival rate in this dataset: 38.38%.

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

| variable | missing_count | missing_percent |
| --- | --- | --- |
| Age | 177 | 19.87 |
| Cabin | 687 | 77.1 |
| Embarked | 2 | 0.22 |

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

| variable | lower_bound | upper_bound | outlier_count |
| --- | --- | --- | --- |
| Age | -6.69 | 64.81 | 11 |
| Fare | -26.72 | 65.63 | 116 |
| SibSp | -1.5 | 2.5 | 46 |
| Parch | 0.0 | 0.0 | 213 |
| FamilySize | -0.5 | 3.5 | 91 |

## Descriptive Statistics

| statistic | Age | Fare | SibSp | Parch | FamilySize |
| --- | --- | --- | --- | --- | --- |
| count | 714.0 | 891.0 | 891.0 | 891.0 | 891.0 |
| mean | 29.7 | 32.2 | 0.52 | 0.38 | 1.9 |
| std | 14.53 | 49.69 | 1.1 | 0.81 | 1.61 |
| min | 0.42 | 0.0 | 0.0 | 0.0 | 1.0 |
| 25% | 20.12 | 7.91 | 0.0 | 0.0 | 1.0 |
| 50% | 28.0 | 14.45 | 0.0 | 0.0 | 1.0 |
| 75% | 38.0 | 31.0 | 1.0 | 0.0 | 2.0 |
| max | 80.0 | 512.33 | 8.0 | 6.0 | 11.0 |

## Exploratory Data Analysis

![Overall survival count](figures/01_survival_count.png)

![Survival by gender](figures/02_gender_survival.png)

![Survival by passenger class](figures/03_class_survival.png)

![Survival by age group](figures/04_age_group_survival.png)

![Age distribution](figures/07_age_distribution.png)

![Fare boxplot](figures/08_fare_boxplot.png)

![Family size survival](figures/09_family_size_survival.png)

![Embarkation survival](figures/05_embarked_survival.png)

## Survival Rate Analysis

### Gender

| Sex | count | survival_rate |
| --- | --- | --- |
| female | 314 | 74.2 |
| male | 577 | 18.89 |

### Passenger class

| Pclass | count | survival_rate |
| --- | --- | --- |
| 1.0 | 216.0 | 62.96 |
| 2.0 | 184.0 | 47.28 |
| 3.0 | 491.0 | 24.24 |

### Age group

| AgeGroup | count | survival_rate |
| --- | --- | --- |
| Child | 69 | 57.97 |
| Teen | 70 | 42.86 |
| Young Adult | 358 | 38.27 |
| Adult | 195 | 40.0 |
| Senior | 22 | 22.73 |

### Fare band

| FareBand | count | survival_rate |
| --- | --- | --- |
| Low | 223 | 19.73 |
| Medium | 224 | 30.36 |
| High | 222 | 45.5 |
| Very High | 222 | 58.11 |

### Family size

| FamilySize | count | survival_rate |
| --- | --- | --- |
| 1.0 | 537.0 | 30.35 |
| 2.0 | 161.0 | 55.28 |
| 3.0 | 102.0 | 57.84 |
| 4.0 | 29.0 | 72.41 |
| 5.0 | 15.0 | 20.0 |
| 6.0 | 22.0 | 13.64 |
| 7.0 | 12.0 | 33.33 |
| 8.0 | 6.0 | 0.0 |
| 11.0 | 7.0 | 0.0 |

### Embarkation port

| Embarked | count | survival_rate |
| --- | --- | --- |
| C | 168 | 55.36 |
| Q | 77 | 38.96 |
| S | 644 | 33.7 |

## Correlation Analysis

Correlation was calculated after simple numeric encoding of selected fields.
Correlation does not prove causation, but it gives a useful first view of linear
relationships with survival.

| feature | correlation_with_survival |
| --- | --- |
| Sex | 0.543 |
| Pclass | -0.338 |
| Fare | 0.257 |
| IsAlone | -0.203 |
| Embarked | -0.17 |
| Parch | 0.082 |
| Age | -0.077 |
| SibSp | -0.035 |
| FamilySize | 0.017 |

![Correlation heatmap](figures/10_correlation_heatmap.png)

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

| model | accuracy | precision | recall | f1_score | roc_auc |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.8101 | 0.7869 | 0.6957 | 0.7385 | 0.8563 |
| XGBoost | 0.7933 | 0.7963 | 0.6232 | 0.6992 | 0.8368 |
| Random Forest | 0.8101 | 0.7966 | 0.6812 | 0.7344 | 0.8342 |
| Decision Tree | 0.7654 | 0.7547 | 0.5797 | 0.6557 | 0.8065 |

![ROC curve comparison](figures/11_model_roc_curves.png)

Confusion matrix figures are saved in `analysis_outputs/figures/` for each model.

Best model by ROC-AUC: **Logistic Regression**.

## Feature Importance Assessment

Permutation importance was calculated on the best model using ROC-AUC as the
scoring metric.

| feature | importance_mean | importance_std |
| --- | --- | --- |
| Sex | 0.2125 | 0.0381 |
| Pclass | 0.0559 | 0.0125 |
| AgeGroup | 0.0172 | 0.0077 |
| SibSp | 0.0172 | 0.0095 |
| Age | 0.0144 | 0.0088 |
| FamilySize | 0.009 | 0.007 |
| IsAlone | 0.0088 | 0.0046 |
| FareBand | 0.0038 | 0.0054 |
| Fare | 0.0026 | 0.0021 |
| Parch | 0.0002 | 0.0026 |
| Embarked | -0.0061 | 0.0057 |

![Feature importance](figures/12_feature_importance.png)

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
