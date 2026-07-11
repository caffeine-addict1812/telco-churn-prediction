# trains logreg + random forest on the churn data, compares them, saves the better one
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

RANDOM_STATE = 42

df = pd.read_csv("data/telco_churn.csv")
df = df.drop(columns=["customerID"])

# TotalCharges has some blank strings for customers with tenure 0 (never billed yet)
# pandas reads the whole column as object because of this, need to fix before modeling
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df["Churn"] = (df["Churn"] == "Yes").astype(int)

cat_cols = df.select_dtypes(include="object").columns.tolist()
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

X = df_encoded.drop(columns=["Churn"])
y = df_encoded["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# only need scaling for logreg, random forest doesn't care about feature scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
log_reg.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(
    n_estimators=300, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE
)
rf.fit(X_train, y_train)


def evaluate(name, y_true, y_pred, y_proba):
    # accuracy alone doesn't mean much here, classes are imbalanced (~26% churn)
    # so a model that just guesses "no" for everyone would still get ~74% accuracy
    print(f"\n--- {name} ---")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred):.3f}")
    print(f"Recall   : {recall_score(y_true, y_pred):.3f}")
    print(f"F1 Score : {f1_score(y_true, y_pred):.3f}")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_proba):.3f}")
    print(classification_report(y_true, y_pred, target_names=["No Churn", "Churn"]))
    return confusion_matrix(y_true, y_pred)


log_pred = log_reg.predict(X_test_scaled)
log_proba = log_reg.predict_proba(X_test_scaled)[:, 1]
cm_log = evaluate("Logistic Regression", y_test, log_pred, log_proba)

rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]
cm_rf = evaluate("Random Forest", y_test, rf_pred, rf_proba)

# just going with whichever has better ROC-AUC
rf_auc = roc_auc_score(y_test, rf_proba)
log_auc = roc_auc_score(y_test, log_proba)
if rf_auc >= log_auc:
    best_name, best_model, best_cm = "random_forest", rf, cm_rf
else:
    best_name, best_model, best_cm = "logistic_regression", log_reg, cm_log
print(f"\nbest model: {best_name}")

plt.figure(figsize=(5, 4))
sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
plt.title(f"Confusion Matrix - {best_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
print("saved outputs/confusion_matrix.png")

# feature importance from the RF regardless of which model won, easier to interpret than logreg coefs
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
plt.figure(figsize=(8, 6))
sns.barplot(x=importances.values, y=importances.index, color="#4C72B0")
plt.title("Top 12 Features - Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
print("saved outputs/feature_importance.png")

# save model + scaler + column order so app.py can load this without retraining
joblib.dump(
    {"model": best_model, "scaler": scaler, "columns": X.columns.tolist(),
     "model_type": best_name},
    "outputs/churn_model.joblib"
)
print("saved outputs/churn_model.joblib")
