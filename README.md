# Retail Expansion Strategy: Predicting Monthly Branch Sales with Regularized Regression

## Overview
This project presents an end-to-end data analysis and regression modeling workflow designed to support retail branch expansion decisions. By evaluating historical branch data across demographic, geographic, and operational factors, the analysis estimates expected monthly revenue (`monthly_sales_thousands`) and identifies the primary variables driving store performance prior to capital allocation.

## Business Problem & Objectives
* **Context:** A retail organization planning new branch openings needs an analytical framework to assess candidate locations before committing capital.
* **Target Variable:** `monthly_sales_thousands` (expected monthly branch sales in thousands).
* **Goals:**
  * Audit data completeness, feature distributions, and potential outliers across existing branches.
  * Diagnose multicollinearity among predictor variables.
  * Compare Ordinary Least Squares (OLS) against regularized regression techniques—Ridge ($L_2$) and Lasso ($L_1$)—to evaluate predictive accuracy and feature behavior.

## Dataset Summary
* **Scope:** 3,000 branches (`branch_id` from `SUC-10001` onward), 8 predictor features, and 1 target variable (`monthly_sales_thousands`).
* **Completeness:** 0 missing values across all columns (no imputation required).
* **Key Features:**
  * **Numeric:** `area_sqm`, `population_3km`, `marketing_budget_thousands`, `nearby_competitors`, `avg_household_income_thousands`
  * **Categorical:** `location_type` (`Shopping Mall`, `Main Avenue`, `Residential Zone`), `parking` (`Yes`, `No`)
* **Initial EDA Finding:** `area_sqm` has a median of ~656.85 m² with a maximum of 4,528.8 m², pointing to right-skewness and high-value outliers that warrant attention during preprocessing and modeling.

## Methodology & Workflow
1. **Environment & Data Loading:** Sets up data manipulation, statistical modeling, visualization, and machine learning tools (`pandas`, `numpy`, `matplotlib`, `seaborn`, `statsmodels`, `scikit-learn`, `scipy`) and loads `linear_regression_dataset.csv`.
2. **Data Quality & Descriptive Statistics:** Checks dataset dimensions, missing values, sample rows, and summary statistics for numeric features.
3. **Exploratory Data Analysis (EDA):** Generates univariate distributions (histograms with KDE) across numerical columns to inspect spread, skewness, and extreme values.
4. **Multicollinearity Diagnostics & Regularized Regression:** Prepares the modeling pipeline to evaluate VIF and compare OLS, Ridge ($L_2$), and Lasso ($L_1$) models (including hyperparameter tuning and pipeline components such as encoding, scaling, and polynomial features).

## Tech Stack
* **Programming & Data:** Python 3, `pandas`, `numpy`, `scipy`
* **Statistics & Machine Learning:** `statsmodels` (including VIF diagnostics), `scikit-learn` (`LinearRegression`, `Ridge`, `Lasso`, `Pipeline`, `OneHotEncoder`, `StandardScaler`, `PolynomialFeatures`, `GridSearchCV`, `RandomizedSearchCV`)
* **Visualization:** `matplotlib`, `seaborn`

## Repository Structure
* `linear_regression.ipynb` *(or notebook filename)* — Main analysis notebook covering data quality checks, EDA, and regression modeling setup.
* `linear_regression_dataset.csv` — Branch-level dataset (3,000 records, 9 columns).
* `README.md` — Project documentation and summary for stakeholders and reviewers.

## How to Run
1. Clone the repository and ensure `linear_regression_dataset.csv` is in the working directory.
2. Install the required Python libraries (`numpy`, `pandas`, `matplotlib`, `seaborn`, `statsmodels`, `scikit-learn`, `scipy`).
3. Open and execute the Jupyter/Colab notebook cells sequentially from top to bottom.
```[cite: 1]
