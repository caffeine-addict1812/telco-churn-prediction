# quick EDA, saves a few plots to outputs/
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
df = pd.read_csv("data/telco_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

sns.countplot(data=df, x="Churn", ax=axes[0, 0])
axes[0, 0].set_title("Churn Distribution")

sns.countplot(data=df, x="Contract", hue="Churn", ax=axes[0, 1])
axes[0, 1].set_title("Churn by Contract Type")
axes[0, 1].tick_params(axis="x", rotation=15)

sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True, ax=axes[1, 0])
axes[1, 0].set_title("Tenure Distribution by Churn")

sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[1, 1])
axes[1, 1].set_title("Monthly Charges by Churn")

plt.tight_layout()
plt.savefig("outputs/eda_overview.png", dpi=150)
print("saved outputs/eda_overview.png")

# just checking how the numeric fields correlate with churn
plt.figure(figsize=(6, 5))
numeric_df = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]].copy()
numeric_df["Churn"] = (df["Churn"] == "Yes").astype(int)
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
print("saved outputs/correlation_heatmap.png")
