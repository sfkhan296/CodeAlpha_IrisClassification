"""
CodeAlpha Data Science Internship — Task 1
Iris Flower Classification

Trains and evaluates ML models to classify Iris flowers (setosa, versicolor,
virginica) based on sepal/petal measurements.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

sns.set_style("whitegrid")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(df.head())
print("\nShape:", df.shape)
print("\nClass distribution:\n", df["species"].value_counts())
print("\nSummary statistics:\n", df.describe())
print("\nMissing values:\n", df.isnull().sum())

df.to_csv("iris_dataset.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Exploratory Data Analysis
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
features = iris.feature_names
for ax, feat in zip(axes.ravel(), features):
    sns.boxplot(data=df, x="species", y=feat, ax=ax, hue="species", legend=False)
    ax.set_title(f"{feat} by species")
plt.tight_layout()
plt.savefig("eda_boxplots.png", dpi=150)
plt.close()

pairplot = sns.pairplot(df, hue="species", diag_kind="hist")
pairplot.savefig("eda_pairplot.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=150)
plt.close()

print("\nEDA plots saved: eda_boxplots.png, eda_pairplot.png, eda_correlation_heatmap.png")

# ---------------------------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------------------------
X = df[features].values
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 4. Train & compare multiple models
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM (RBF kernel)": SVC(kernel="rbf", random_state=RANDOM_STATE),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
}

results = {}
print("\n" + "=" * 60)
print("MODEL TRAINING & EVALUATION")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    results[name] = {
        "test_accuracy": acc,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "model": model,
        "y_pred": y_pred,
    }
    print(f"\n{name}:")
    print(f"  Test Accuracy      : {acc:.4f}")
    print(f"  5-Fold CV Accuracy : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ---------------------------------------------------------------------------
# 5. Best model — detailed report
# ---------------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["test_accuracy"])
best = results[best_name]
print("\n" + "=" * 60)
print(f"BEST MODEL: {best_name} (Test Accuracy = {best['test_accuracy']:.4f})")
print("=" * 60)
print("\nClassification Report:\n")
print(classification_report(y_test, best["y_pred"], target_names=iris.target_names))

cm = confusion_matrix(y_test, best["y_pred"])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title(f"Confusion Matrix — {best_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix_best_model.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 6. Model comparison chart
# ---------------------------------------------------------------------------
comparison_df = pd.DataFrame({
    name: {"Test Accuracy": r["test_accuracy"], "CV Mean Accuracy": r["cv_mean"]}
    for name, r in results.items()
}).T

plt.figure(figsize=(9, 5))
comparison_df.plot(kind="bar", ax=plt.gca())
plt.title("Model Comparison: Test vs Cross-Validation Accuracy")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.ylim(0.8, 1.02)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.close()

print("\nSaved: confusion_matrix_best_model.png, model_comparison.png")
print("\nDone! All outputs saved in the current directory.")
