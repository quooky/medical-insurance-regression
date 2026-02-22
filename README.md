# Medical Insurance Charges — Regression Analysis

> Final Project: Predicting individual medical insurance costs using multiple regression models on the [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance).

---

## 1. Dataset Description

This dataset contains 1,338 patient records with the following features:

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Numerical | Age of the patient (18–64) |
| `sex` | Categorical | Gender of the patient (male/female) |
| `bmi` | Numerical | Body Mass Index — a measure of body fat based on height and weight |
| `children` | Numerical (discrete) | Number of dependents covered by the insurance (0–5) |
| `smoker` | Categorical | Whether the patient is a smoker (yes/no) |
| `region` | Categorical | Residential area in the US (southwest, southeast, northwest, northeast) |
| `charges` | Numerical (target) | Individual medical costs billed by health insurance |

The numerical features (`age`, `bmi`, `children`) can directly serve as predictors in a regression model, while the categorical features (`sex`, `smoker`, `region`) need to be one-hot encoded before modeling. The `smoker` feature is expected to be a particularly strong predictor, as smoking is well-known to increase medical costs. The `bmi` feature may interact with `smoker` status, since obese smokers are at higher risk for costly health conditions. The `region` feature allows us to examine whether geographic location plays a role in insurance pricing.

---

## 2. Analysis Objective

The main objective of this analysis is to build a regression model that can accurately predict individual medical insurance charges based on patient characteristics. Specifically, we aim to:

1. **Explore the data** to understand the distribution of features and identify potential transformations needed (e.g., log transformation of the skewed target variable `charges`).
2. **Compare multiple regression models** — Linear Regression, Ridge, Lasso, and ElasticNet — using cross-validated hyperparameter tuning (GridSearchCV) to determine which model and configuration yields the best predictive performance.
3. **Evaluate model performance** on an unseen holdout test set using R² as the primary metric, ensuring that our results generalize beyond the training data.
4. **Identify the key drivers** of insurance charges by analyzing which features have the most influence on predictions.

Our initial hypothesis is that **smoker status** will be the single most important predictor of insurance charges, with smokers incurring significantly higher costs compared to non-smokers.

---

## 3. Model Comparison

We explored the numerical features for skewness and found that `charges` is heavily right-skewed (1.516), prompting a log transformation of the target variable. Categorical features were one-hot encoded, and all models were wrapped in pipelines with Polynomial Features and Standard Scaling.

Four regression models were compared using `GridSearchCV` with 5-fold cross-validation on an 80/20 train/test split:

| Model | Description |
|-------|-------------|
| Linear Regression | Baseline with no regularization |
| Ridge | L2 regularization to reduce overfitting |
| Lasso | L1 regularization for feature selection |
| ElasticNet | Combined L1/L2 regularization |

Each model was tuned over polynomial degree (1–3), interaction-only features, and model-specific hyperparameters (alpha, l1_ratio). The best model was selected based on the highest Test R² score.

For full implementation details, see the [Jupyter Notebook](https://github.com/quooky/medical-insurance-regression/blob/main/IBM-Linear%20Regression%20Finalproject.ipynb).

---

## 4. Findings & Interpretation

![Actual vs Predicted colored by Features](plot.png)

From the model comparison and the colored scatter plots, we can draw the following conclusions:

- **Smoker status** is by far the strongest predictor of insurance charges. Smokers form a clearly separate cluster with significantly higher costs, confirming our initial hypothesis that smokers would incur higher charges compared to all other groups.
- **Age** shows a clear gradient — older patients tend to have higher charges, which aligns with the expectation that medical costs increase with age.
- **BMI** has a moderate effect, with higher BMI values associated with higher charges, particularly among smokers.
- **Children** shows no clear visual pattern in the predictions, suggesting it has minimal impact on charges.

The model comparison via GridSearchCV allowed us to systematically evaluate different regression approaches and polynomial feature combinations, selecting the best-performing model based on cross-validated R² scores.

---

## 5. Evaluation & Future Steps

While the model performs well overall, there are several limitations and opportunities for improvement:

### Identified Flaws and Limitations

- The model struggles with a subset of patients in the mid-range of actual charges (around log values 9.5–10.5), where predictions deviate noticeably from the actual values. These are likely smokers with moderate charges that the linear model cannot fully capture.
- Polynomial features of degree 3 can lead to overfitting, especially with a relatively small dataset of 1,338 records. The gap between cross-validation scores and test scores should be monitored for signs of this.
- The dataset does not account for other important factors that affect insurance costs, such as pre-existing conditions, medication usage, frequency of doctor visits, or type of insurance plan.
- The interaction between `smoker` and `bmi` likely plays a significant role — smokers with high BMI may face disproportionately higher charges — but this interaction is only partially captured by polynomial features.

### Plan of Action for Future Work

- **Additional data:** Collecting more patient records and including features such as pre-existing conditions, lifestyle habits, and plan type would likely improve predictive accuracy.
- **Alternative models:** Tree-based models such as Random Forest or Gradient Boosting (e.g., XGBoost) could better capture the non-linear relationships and interactions between features, particularly the smoker-BMI interaction.
- **Feature engineering:** Creating explicit interaction terms (e.g., `smoker × bmi`), age groups, or BMI categories could provide additional predictive power beyond what polynomial features offer.
- **Residual analysis:** A deeper analysis of the residuals could help identify systematic patterns in the errors and guide further model improvements.
