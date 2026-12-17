import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Load dataset and check row count
FILE_NAME = "bank_customer_churn.csv"
df = pd.read_csv(FILE_NAME)

print("Initial shape (rows, columns):", df.shape)
if len(df) != 10000:
    print(f"Note: Loaded {len(df)} rows (target for full dataset is 10,000 rows).")

# Identify target column (handles 'Exited' or 'Churn')
target_col = "Exited" if "Exited" in df.columns else "Churn"
print("Target distribution:\n", df[target_col].value_counts())

# 2. Data cleaning & feature engineering
df = df.drop_duplicates().copy()

drop_cols = [c for c in ["RowNumber", "CustomerId", "Surname", "id"] if c in df.columns]
X = df.drop(columns=drop_cols + [target_col])
y = df[target_col]

if "Balance" in X.columns and "EstimatedSalary" in X.columns:
    X["BalanceToSalary"] = X["Balance"] / (X["EstimatedSalary"] + 1.0)

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# 3. Train/test split (80/20 stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

# 4. Compare two models: Logistic Regression & Decision Tree
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42),
}

results = []
fitted_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    fitted_pipelines[name] = (pipe, y_pred)

    metrics_dict = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }
    results.append(metrics_dict)

    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, digits=4))

    # --- SINGLE-MODEL CHARTS ---
    slug = name.lower().replace(" ", "_")

    # Single confusion matrix
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{slug}_cm.png", dpi=300)
    plt.close()

    # Single model metrics bar chart
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    metric_vals = [metrics_dict[m] for m in metric_names]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(metric_names, metric_vals, color=["#2b5c8f", "#388e3c", "#f57c00", "#7b1fa2"])
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{name} - Performance Metrics")
    ax.set_ylabel("Score")
    for bar, val in zip(bars, metric_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{slug}_metrics.png", dpi=300)
    plt.close()

results_df = pd.DataFrame(results)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

# Single-model feature importance chart for Decision Tree
dt_pipe, _ = fitted_pipelines["Decision Tree"]
feature_names = dt_pipe.named_steps["prep"].get_feature_names_out()
importances = dt_pipe.named_steps["model"].feature_importances_

imp_series = (
    pd.Series(importances, index=feature_names)
    .sort_values(ascending=False)
    .head(10)
    .sort_values(ascending=True)
)

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh(imp_series.index, imp_series.values, color="#2b5c8f")
ax.set_title("Decision Tree - Top 10 Feature Importances")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("decision_tree_feature_importance.png", dpi=300)
plt.close()

# --- BOTH-MODELS COMPARISON CHARTS ---
# Side-by-side confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, (_, y_pred)) in zip(axes, fitted_pipelines.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"{name} - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=300)
plt.close()

# Side-by-side metric comparison bar chart
metrics_plot = results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score"]]
ax = metrics_plot.plot(kind="bar", figsize=(8.5, 4.8), rot=0)
plt.ylim(0, 1.08)
plt.title("Model Comparison: Logistic Regression vs. Decision Tree")
plt.ylabel("Score")
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.close()

print(
    "\nSaved single-model and comparison charts inside ml5:\n"
    "- logistic_regression_cm.png & logistic_regression_metrics.png\n"
    "- decision_tree_cm.png, decision_tree_metrics.png & decision_tree_feature_importance.png\n"
    "- confusion_matrices.png & model_comparison.png"
)