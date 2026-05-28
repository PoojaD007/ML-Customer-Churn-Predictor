from pathlib import Path

import pandas as pd
import streamlit as st

from src.model_utils import load_model

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊")
st.title("📊 ML Customer Churn Predictor")
st.write("Enter customer details to estimate churn risk.")

if not Path("models/churn_model.joblib").exists():
    st.warning("Model not found. Run `python train.py` first.")
    st.stop()

model = load_model("models/churn_model.joblib")

with st.form("churn_form"):
    tenure_months = st.slider("Tenure months", 0, 120, 12)
    monthly_charges = st.number_input("Monthly charges", min_value=0.0, value=75.0)
    total_charges = st.number_input("Total charges", min_value=0.0, value=900.0)
    support_calls = st.slider("Support calls", 0, 20, 3)
    contract_type = st.selectbox("Contract type", ["month-to-month", "one-year", "two-year"])
    internet_service = st.selectbox("Internet service", ["fiber", "dsl", "none"])
    payment_method = st.selectbox("Payment method", ["electronic-check", "credit-card", "bank-transfer"])
    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_calls": support_calls,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
        }
    ])
    probability = float(model.predict_proba(row)[0][1])
    st.metric("Churn probability", f"{probability:.2%}")
    st.write("Risk level:", "High" if probability >= 0.7 else "Medium" if probability >= 0.4 else "Low")
