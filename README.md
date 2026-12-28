# Churn-Guard
Built an end-to-end customer churn prediction system for a telecom company using demographics, usage patterns, billing & payment, complaints & service, network quality and NPS data. 
 Business Problem: Company is experiencing accelerating customer churn across key segments — with high-value customers leaving silently before any retention team can intervene. Reactive strategies are too late and too costly. 
 Project Objective: This project aims to shift the company from reactive to proactive retention through data-driven prediction and insight.  
 Project Workflow: Predict Churn Probability -> Identify Key Drivers -> Enable Proactive Retention -> Improve Customer Lifetime Value (CLV). 
 Performed data validation to check missing data, inconsistency, logical errors and data distribution.  
 Performed EDA (Exploratory Data Analysis) using Pandas, NumPy and Seaborn, which revealed clear behavioral patterns & insights that precede churn such as Low-tenure vulnerability, Unresolved complaints, Unexpected Bill, Usage drop, Silent churn without complaint. 
 Performed feature engineering to create behavioral features such as Usage drop indicator, Bill shock Flags, Engagement score, Payment risk, Network quality indicator, and also a "silent risk" indicator for unhappy customers with no active complaints. 
 Performed Data Preprocessing which includes categorical data encoding using One-hot encoding. 
 Create Dependent and Independent variables -> split the data using train_test_split -> Scaling the data for ML model using StandardScaler. 
 Trained binary classification ML models (Logistic Regression, Random Forest Classifier, XGB Classifier) and addressed class imbalance using scale_pos_weight.  
 Hyperparameter Tuning: optimizing the best model via GridSearchCV with 5-fold crossvalidation (parameters like: learning_rate, max_depth, n_estimator) and evaluated 
performance using Recall, Precision and ROC-AUC score.  
 Threshold tuning (best threshold 0.4) for 80%+ Recall on churn detection. prioritizing Recall as the primary business metric to minimize missing churners because missing churners is more critical than false positives. 
 Identified network issues, late payments, competitor offers, and usage drop, negative NPS(net promoter score) and bill shock as top churn drivers. 
 Developed an interactive Streamlit user interface for business users to view risk segments, revenue-at-risk, and recommended retention actions as per customer segments. 
 Business Impact: Early, accurate churn prediction translates directly into measurable commercial outcomes across the customer lifecycle. 
Technologies: Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Logistic Regression, Random Forest, XGBoost, GridSearchCV, Matrix, Streamlit 
