import streamlit as st
import joblib
import pandas as pd

# Load trained objects
model = joblib.load("model/churn_model.pkl")
scaler = joblib.load("model/scaler.pkl")
feature_names = joblib.load("model/feature_names.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📉 Customer Churn Prediction App")

# User Inputs
tenure = st.slider("Customer Tenure (months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", min_value=20.0, max_value=150.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# Raw input
raw_input = {
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": tenure * monthly_charges,
    "Contract": contract,
    "InternetService": internet_service
}

# Convert to DataFrame
input_df = pd.DataFrame([raw_input])

# Encode categorical variables
input_df_encoded = pd.get_dummies(input_df, drop_first=True)

# Align with training features
input_df_encoded = input_df_encoded.reindex(
    columns=feature_names,
    fill_value=0
)

# Scale input
input_scaled = scaler.transform(input_df_encoded)

# Prediction
if st.button("Predict Churn"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer is likely to churn (Probability: {probability:.2%})")
    else:
        st.success(f"✅ Customer is likely to stay (Probability: {probability:.2%})")
