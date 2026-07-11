# fake churn dataset generator, matches the columns of the real kaggle telco churn csv
# in case you don't have the actual data
import numpy as np
import pandas as pd

np.random.seed(42)
N = 7043  # matches size of the classic Telco churn dataset

genders = np.random.choice(["Male", "Female"], N)
senior = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], N, p=[0.30, 0.70])

tenure = np.random.exponential(scale=20, size=N).astype(int)
tenure = np.clip(tenure, 0, 72)

contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.21, 0.24]
)
phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    np.random.choice(["Yes", "No"], N, p=[0.42, 0.58])
)
internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22]
)

def dependent_service(internet):
    return np.where(internet == "No", "No internet service",
                     np.random.choice(["Yes", "No"], len(internet), p=[0.29, 0.71]))

online_security = dependent_service(internet_service)
online_backup = dependent_service(internet_service)
device_protection = dependent_service(internet_service)
tech_support = dependent_service(internet_service)
streaming_tv = dependent_service(internet_service)
streaming_movies = dependent_service(internet_service)

paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.59, 0.41])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    N, p=[0.34, 0.23, 0.22, 0.21]
)

base_charge = 20
monthly_charges = (
    base_charge
    + (internet_service == "Fiber optic") * np.random.uniform(30, 55, N)
    + (internet_service == "DSL") * np.random.uniform(10, 25, N)
    + (phone_service == "Yes") * np.random.uniform(5, 15, N)
    + (streaming_tv == "Yes") * np.random.uniform(5, 12, N)
    + (streaming_movies == "Yes") * np.random.uniform(5, 12, N)
    + np.random.normal(0, 3, N)
)
monthly_charges = np.round(np.clip(monthly_charges, 18, 120), 2)
total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 20, N), 2)
total_charges = np.clip(total_charges, 0, None)

# Churn probability driven by realistic risk factors
churn_score = (
    -0.04 * tenure
    + 0.02 * monthly_charges
    + (contract == "Month-to-month") * 1.6
    + (contract == "One year") * 0.4
    + (internet_service == "Fiber optic") * 0.5
    + (online_security == "No") * 0.35
    + (tech_support == "No") * 0.35
    + (paperless_billing == "Yes") * 0.25
    + (payment_method == "Electronic check") * 0.4
    + (senior == 1) * 0.3
    + (partner == "No") * 0.2
    - 3.2  # intercept to control base rate
)
churn_prob = 1 / (1 + np.exp(-churn_score))
churn = np.where(np.random.uniform(0, 1, N) < churn_prob, "Yes", "No")

df = pd.DataFrame({
    "customerID": [f"{i:04d}-{''.join(np.random.choice(list('ABCDEFGHIJKLMNOP'), 5))}" for i in range(N)],
    "gender": genders,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn,
})

df.to_csv("data/telco_churn.csv", index=False)
print(f"Generated {len(df)} rows -> data/telco_churn.csv")
print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.2%}")
