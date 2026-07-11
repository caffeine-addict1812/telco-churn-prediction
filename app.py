# streamlit app to demo the churn model
# run with: streamlit run app.py
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("outputs/churn_model.joblib")

bundle = load_model()
model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]
model_type = bundle["model_type"]

st.title("📉 Customer Churn Predictor")
st.caption(f"Model in use: **{model_type}**")

st.write("Enter a customer's profile to estimate their churn probability.")

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )

with col2:
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

if st.button("Predict Churn Risk", type="primary"):
    total_charges = monthly_charges * tenure

    raw = {
        "gender": "Male", "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner, "Dependents": "No", "tenure": tenure,
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": internet,
        "OnlineSecurity": online_security, "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": tech_support,
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
    }
    input_df = pd.DataFrame([raw])
    cat_cols = input_df.select_dtypes(include="object").columns.tolist()
    input_encoded = pd.get_dummies(input_df, columns=cat_cols, drop_first=True)
    input_encoded = input_encoded.reindex(columns=columns, fill_value=0)

    if model_type == "logistic_regression":
        input_final = scaler.transform(input_encoded)
    else:
        input_final = input_encoded

    proba = model.predict_proba(input_final)[0, 1]
    pred = "Churn" if proba >= 0.5 else "No Churn"

    st.divider()
    st.metric("Predicted Churn Probability", f"{proba:.1%}")
    if pred == "Churn":
        st.error(f"⚠️ High risk: this customer is likely to churn ({proba:.1%})")
    else:
        st.success(f"✅ Low risk: this customer is likely to stay ({proba:.1%} churn probability)")

st.divider()
st.caption("Built with scikit-learn + Streamlit · See the full pipeline on GitHub.")
