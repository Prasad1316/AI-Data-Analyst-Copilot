"""Generates a synthetic telecom-churn style dataset (~26% churn) with some missing values."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 3000
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
internet = rng.choice(["Fiber optic", "DSL", "No"], n, p=[0.44, 0.34, 0.22])
tenure = rng.integers(1, 73, n)
payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n)
senior = rng.choice([0, 1], n, p=[0.84, 0.16])
support = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
monthly = np.round(np.where(internet == "Fiber optic", 80, np.where(internet == "DSL", 55, 25))
                   + rng.normal(0, 10, n), 2).clip(18)
total = np.round(monthly * tenure + rng.normal(0, 50, n), 2).clip(18)

logit = (-1.2 + 1.3 * (contract == "Month-to-month") - 0.9 * (contract == "Two year")
         + 0.6 * (internet == "Fiber optic") - 0.035 * tenure + 0.012 * (monthly - 60)
         + 0.4 * (payment == "Electronic check") - 0.5 * (support == "Yes") + 0.3 * senior)
churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "CustomerID": [f"C{100000 + i}" for i in range(n)], "Tenure": tenure, "Contract": contract,
    "InternetService": internet, "PaymentMethod": payment, "SeniorCitizen": senior,
    "TechSupport": support, "MonthlyCharges": monthly, "TotalCharges": total,
    "Churn": np.where(churn == 1, "Yes", "No"),
})
df.loc[rng.choice(n, 40, replace=False), "TotalCharges"] = np.nan
df.to_csv("sample_data/churn_sample.csv", index=False)
print(df.shape, df["Churn"].value_counts(normalize=True).round(3).to_dict())
