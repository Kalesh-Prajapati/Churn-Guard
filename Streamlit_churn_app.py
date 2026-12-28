# Churn Prediction & Retention Dashboard App

# Import Libraries
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="Churn Dashboard", layout="wide")
    
st.title("Customer Churn Prediction & Retention Dashboard")


# Upload Data (user input)
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Feature Engineering

    # NPS score segmentation
    def nps_segment(score):
        if score <= 0:
            return 'unhappy'
        elif score <= 50:
            return 'satisfied'
        else:
            return 'loyal'

    df['nps_segments'] = df['nps_score'].apply(nps_segment)

    # Customer Tenure(months) segmentation
    def tenure_segment(tenure):
        if tenure <= 6:
            return '0-6'
        elif tenure <= 12:
            return '6-12'
        elif tenure <= 24:
            return '12-24'
        elif tenure <= 60:
            return '24-60'
        else:
            return '60+'

    df['tenure_segments'] = df['tenure_months'].apply(tenure_segment)

    # Usage / Network
    df['usage_intensity'] = (df['avg_data_gb_month'] + df['avg_voice_mins_month'] / 100 + df['sms_count_month'] / 50).round(2)
    df['network_issues'] = (df['network_issues_3m'] * 2 + df['dropped_call_rate'] * 10 + (1 / (df['avg_data_speed_mbps'] + 1)) * 50).round(2)

    # Bill / Payment
    df['bill_increase_flag'] = (df['total_charges'] - (df['monthly_charges']*df['tenure_months'])).round(2)
    df['bill_increase_flag'] = (df['bill_increase_flag'] > 0).astype(int)

    df['payment_score'] = ((df['late_payment_flag_3m'] * 2) + (df['avg_payment_delay_days'] > 4).astype(int))

    # Engagement
    df['engagement_30d'] = df['app_logins_30d'] + df['selfcare_transactions_30d']

    # Service
    df['complaint_frequency'] = (df['num_complaints_12m'] / 12).round(2)
    df["service_score"] = (df["num_complaints_3m"] * 2 + df["call_center_interactions_3m"] * 1.5 + df["last_complaint_resolution_days"] * 1)

    # Silent churn (customers who are not happy but also not complaining are going to silently churn.)
    df['silent_risk'] = ((df['num_complaints_3m'] == 0) & (df['nps_score'] < 0)).astype(int)

    # Offers
    df['offer_failure'] = ((df['retention_offer_accepted_flag'] == 0) & (df['received_competitor_offer_flag'] == 1)).astype(int)


    # Model Training(Variables -> Encoding -> train-test split -> Grid search -> model training -> best estimator -> prediction)
    X = df.drop(['is_churn', 'customer_id'], axis=1)
    y = df['is_churn']

    X = pd.get_dummies(X)


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    

    weight = (len(y_train[y_train==0]) / len(y_train[y_train==1]))

    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.001, 0.01, 0.1],
    }

    xgb = XGBClassifier(scale_pos_weight=weight, random_state=42,)

    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=5)

    grid_search.fit(X_train, y_train)

    model = grid_search.best_estimator_

    # Evaluation Metric:
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    st.write(f"AUC Score: {auc:.4f}")


    # Predictions:
    df['churn_probability'] = model.predict_proba(X)[:, 1]

    def risk_segment(prob):
        if prob > 0.7:
            return "High Risk"
        elif prob > 0.4:
            return "Medium Risk"
        else:
            return "Low Risk"

    df['risk_segment'] = df['churn_probability'].apply(risk_segment)


    # Retention Actions:
    def retention_action(row):
        if row['risk_segment'] == "High Risk":
            if row['network_issues_3m'] > 2:
                return "Priority network fix"
            elif row['avg_payment_delay_days'] > 4:
                return "Flexible Payment Plan"
            elif row['received_competitor_offer_flag'] == 1:
                return "Counter offer"
            else:
                return "Retention Discount"

        elif row['risk_segment'] == "Medium Risk":
            if row['bill_increase_flag'] == 1:
                return "Billing Adjustment Offer"
            else:
                return "Personalized offer"

        else:
            return "Loyalty rewards + Upsell Premium Plan"

    df['retention_action'] = df.apply(retention_action, axis=1)


    # UI Layout:
    st.sidebar.header("Filters")
    risk_filter = st.sidebar.selectbox("Risk Segment", ["All", "High Risk", "Medium Risk", "Low Risk"])

    filtered_df = df if risk_filter == "All" else df[df["risk_segment"] == risk_filter]

    # Silent churn
    st.subheader("Silent Risk Customers")
    silent_risk = df['silent_risk'].sum()
    st.write(f"No. of Silent Risk Customers : {silent_risk}")

    # Revenue at Risk:
    df['revenue_at_risk'] = df['churn_probability'] * df['arpu']

    st.subheader("Revenue at Risk")
    total_risk = df['revenue_at_risk'].sum()
    high_risk_revenue = df[df['risk_segment']=="High Risk"]["revenue_at_risk"].sum()
    st.write(f"Revenue at High Risk: {high_risk_revenue:.2f}")

    st.subheader("Revenue at Risk by Segment")
    st.bar_chart(df.groupby('risk_segment')['revenue_at_risk'].sum())

    # Insight Charts:
    st.subheader("Churn by Risk Segment")
    st.bar_chart(df['risk_segment'].value_counts())

    st.subheader("Churn by NPS Segment")
    st.bar_chart(df['nps_segments'].value_counts())

    st.subheader("Avg Churn Probability by Plan Type")
    plan_churn = df.groupby('plan_type')['churn_probability'].mean()
    st.bar_chart(plan_churn)

    st.subheader("Churn by Region")
    region_churn = df.groupby('region_circle')['churn_probability'].mean()
    st.bar_chart(region_churn)

    st.subheader("Churn vs Tenure")
    tenure_churn = df.groupby('tenure_months')['churn_probability'].mean()
    st.line_chart(tenure_churn)

    st.subheader("Complaints vs Churn Probability")
    st.scatter_chart(data=df, x='num_complaints_3m', y='churn_probability')

    # Table:
    st.subheader("Customer Risk Table")
    st.dataframe(filtered_df[[
        'customer_id',
        'churn_probability',
        'risk_segment',
        'retention_action'
    ]])


    # Customer Search:
    st.subheader("Customer Search")

    selected_customer = st.selectbox("Select Customer", df['customer_id'].unique())

    custm = df[df['customer_id'] == selected_customer].iloc[0]

    st.write("### Customer Insights")
    st.write(f"Churn Probability: {custm['churn_probability']:.2f}")
    st.write(f"Risk Segment: {custm['risk_segment']}")
    st.write(f"Recommended Action: {custm['retention_action']}")

    st.write("### Key Signals")
    st.write({
        "Complaints (3M)": custm['num_complaints_3m'],
        "Payment Delay": custm['avg_payment_delay_days'],
        "Network Issues": custm['network_issues_3m'],
        "Engagement": custm['engagement_30d']
    })

else:
    st.info("Please upload a CSV file to start.")
# =================================================================================