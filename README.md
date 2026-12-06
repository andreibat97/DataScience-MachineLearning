# Retail Expansion Strategy: Predicting Monthly Branch Sales with Regularized Regression

## Overview
Data Analytics Portfolio
A collection of end-to-end data analytics and machine learning projects built around realistic business problems. Each notebook covers business framing, data quality, exploratory analysis, modeling, evaluation, and business interpretation.

The focus is on clear reasoning: why methods were chosen, how data was validated, and how results translate into actionable recommendations.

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
Projects Overview
Project	File	Business Theme	Techniques
1	notebooks/1.linear_regression_regularization.ipynb	Retail expansion, sales forecasting	OLS, Ridge, Lasso, VIF
2	notebooks/2.logistic_regression_regularization.ipynb	Telecom churn prediction	Logistic Regression, Ridge, Lasso, VIF, ROC/AUC
3	notebooks/3.knn_regression_classification.ipynb	E-commerce recommendation and pricing	k-NN Classification, k-NN Regression, GridSearch
4	notebooks/4.naive_bayes.ipynb	Customer support ticket routing	Multinomial Naive Bayes, TF-IDF, cost-sensitive routing
5	notebooks/5.Decision_Trees_1.ipynb	Real-time fraud detection	Decision Trees, Random Forest, Extra Trees, calibration
6	notebooks/6.Decision_Trees_2.ipynb	B2B high-value churn prevention	Decision Tree, AdaBoost, Gradient Boosting, XGBoost, Stacking
7	notebooks/7.support_vector_machine.ipynb	Logistics delivery performance	SVC, SVR, kernel comparison, financial ROI modeling

## Projects
**1. linear_regression_regularization.ipynb:**
Retail Expansion Strategy: Predicting Monthly Branch Sales with Regularized Regression
A retail company needed to evaluate potential branch locations before committing capital. The goal was to predict monthly revenue from demographic, geographic, and operational variables and identify the key drivers of store performance.
The project covers EDA, multicollinearity diagnostics (VIF), feature scaling, and a comparison of OLS, Ridge (L2), and Lasso (L1) regression using 3,000 branches and 8 features. Right-skewed variables were addressed before modeling.

Skills: EDA, VIF, feature scaling, Ridge and Lasso regularization, cross-validated tuning, RMSE/MAE/R2 evaluation, business interpretation of coefficients.

**2. logistic_regression_regularization.ipynb:**
Customer Retention Strategy: Predicting Churn Risk with Regularized Classification
A telecom company needed to identify at-risk subscribers before they cancel. The goal was to predict churn probability and quantify the key drivers of retention.
The project uses 4,000 customers with a 67/33 class split, requiring stratified splitting and precision-recall monitoring. Categorical encoding is intentional: ordinal for contract_type, one-hot with drop='first' for payment_method. Logistic Regression, Ridge (L2), and Lasso (L1) are compared with StratifiedKFold and hyperparameter tuning.

Skills: classification EDA, class imbalance handling, ordinal and one-hot encoding, VIF, Ridge and Lasso regularization, hyperparameter tuning, ROC/AUC and confusion matrix analysis, odds ratio interpretation.

**3. knn_regression_classification.ipynb:**
E-Commerce Intelligence System: Product Recommendation and Pricing using k-NN
A specialty retail business wanted to improve cross-selling and personalization. The project uses k-NN for two tasks: recommending the optimal complementary product category and predicting customer willingness to pay for the recommended bundle.
The dataset has 3,000 customers and 5 balanced target classes. A ColumnTransformer applies ordinal, one-hot, and MinMax scaling so distance metrics are consistent. VIF confirms no harmful collinearity. Tuning uses a two-stage search (RandomizedSearchCV then GridSearchCV) with StratifiedKFold and F1 macro. The best model (distance-weighted, k=24, Manhattan) reaches about 0.90 test accuracy.

Skills: k-NN classification and regression, ColumnTransformer pipelines, ordinal and one-hot encoding, MinMax scaling, VIF, RandomizedSearchCV and GridSearchCV, StratifiedKFold, confusion matrix and regression metrics.

**4. naive_bayes.ipynb:**
Customer Support Ticket Classification and Automated Routing Pipeline
A support operation needed to reduce manual triage overhead and improve First Response Time. The goal was to classify tickets into Technical Support, Billing, and Cancellations, and design a routing system that balances automation with service quality.
The dataset has 1,500 tickets with text and operational metadata. Three Multinomial Naive Bayes architectures are benchmarked: text-only TF-IDF, multimodal (text plus metadata), and domain-engineered with keyword flags. An 85% confidence threshold automates about 95% of tickets with over 99% accuracy in the automated queue. A custom financial cost matrix quantifies operational savings and drives model selection.

Skills: text preprocessing, stemming, TF-IDF, ColumnTransformer with multimodal features, Multinomial Naive Bayes, GridSearchCV with StratifiedKFold, confidence thresholding, cost-sensitive evaluation, business translation of model outputs.

**5. Decision_Trees_1.ipynb:**
Real-Time Fraud Detection and Risk-Based Authentication Policy
A financial institution needed to intercept fraudulent transactions without blocking legitimate users. The goal was to build tree-based models that maximize fraud capture while minimizing false positives, and to translate model outputs into an operational approve, challenge, or block policy.
The dataset has 3,000 transactions with about 6% fraud, so accuracy is misleading and optimization focuses on Recall, Precision, F1, and ROC-AUC. Three architectures are compared: Decision Tree, Random Forest with OOB scoring, and Extra Trees. Each model is tuned in two stages (RandomizedSearchCV for broad exploration, GridSearchCV for refinement) using StratifiedKFold. The project contrasts Gini impurity with test-set Permutation Importance to validate true fraud drivers, applies Brier Score and calibration curves to verify probabilistic reliability, and simulates a three-zone policy to measure net financial impact.

Skills: class imbalance handling, decision trees, Random Forest with OOB, Extra Trees, two-stage hyperparameter tuning, Gini vs Permutation Importance, Brier Score and calibration diagnostics, cost-based threshold policy design, ROC/AUC and confusion matrix analysis.

**6. decision_Trees_2.ipynb:**
Enterprise B2B High-Value Churn: Boosting and Stacking Modelling Report
A B2B company needed to predict which corporate accounts are likely to cancel within the next 60 days so the retention team could prioritize outreach and allocate resources.
The dataset contains 3,000 accounts with a near-balanced churn split. The project compares a regularized Decision Tree, AdaBoost, Gradient Boosting, XGBoost, and a Stacking ensemble. account_id is dropped as an identifier, contract_start_date is transformed into days_contract, and the encoder is fit only on training data to prevent leakage. Each model is tuned with cross-validation on the training set. A business prioritization step ranks accounts by predicted churn probability multiplied by contract value, producing a focused list for the retention team.

Skills: feature engineering with date conversion, two-stage hyperparameter tuning, boosting algorithms (AdaBoost, Gradient Boosting, XGBoost), Stacking with out-of-fold probabilities, ROC-AUC and F1 on the churn class, expected revenue at risk, ranked-risk workflows for retention.

**7. support_vector_machine.ipynb:**
End-to-End Shipment Delivery Analysis: SVC, SVR, and Financial Modeling
A logistics operation needed to predict on-time vs. delayed shipments, estimate delay durations, and quantify the financial return of using model predictions to trigger proactive interventions.
The dataset contains 4,000 shipments with mixed categorical and numerical features. A preprocessing pipeline handles ordinal encoding for traffic_level, one-hot encoding for weather, vehicle type, region, warehouse zone, and day of week, and median imputation plus StandardScaler for numerical variables. Support Vector Classifier models are compared with RandomizedSearchCV and StratifiedKFold. Support Vector Regressor models are tuned with KFold. A financial simulation compares no intervention against SVC-triggered and SVR-triggered expedited routing strategies, demonstrating a 55% to 58% reduction in total incurred cost.

Skills: mixed-feature preprocessing pipelines, SVC and SVR with linear, polynomial, and RBF kernels, RandomizedSearchCV with StratifiedKFold and KFold, classification and regression evaluation, financial cost modeling, and business translation of model outputs into logistics policy.

Analytical Workflow
Each project follows a consistent structure:

Business problem definition.
Data quality and descriptive statistics.
Exploratory data analysis.
Statistical diagnostics (multicollinearity, assumptions).
Preprocessing with clear encoding and scaling rationale.
Modeling with cross-validation and hyperparameter tuning.
Evaluation with task-appropriate metrics.
Business interpretation and recommendations.

## Tools and Libraries
Python, pandas, NumPy, scikit-learn, statsmodels, scipy, nltk, xgboost, matplotlib, seaborn, Jupyter Notebook, Google Colab.

## Repository Structure

The repository is organized into dedicated folders for datasets, notebooks, and generated visualizations:

```text
.
├── datasets/
│   ├── desicion_tree1_dataset.csv
│   ├── desicion_tree2_dataset.csv
│   ├── knn_dataset.csv
│   ├── linear_regression_dataset.csv
│   ├── logistic_regression_dataset.csv
│   ├── naive_baye_dataset.csv
│   └── svc_svr_dataset.csv
├── notebooks/
│   ├── 1.linear_regression_regularization.ipynb
│   ├── 2.logistic_regression_regularization.ipynb
│   ├── 3.knn_regression_classification.ipynb
│   ├── 4.naive_bayes.ipynb
│   ├── 5.Decision_Trees_1.ipynb
│   ├── 6.Decision_Trees_2.ipynb
│   └── 7.support_vector_machine.ipynb
├── pictures_generated/
└── README.md
