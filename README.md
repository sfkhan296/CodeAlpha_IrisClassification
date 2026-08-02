# CodeAlpha_IrisClassification

**Task 1 — Iris Flower Classification** | CodeAlpha Data Science Internship

## Overview
Classifies Iris flowers (*setosa*, *versicolor*, *virginica*) using sepal/petal
measurements. Compares five classification algorithms and reports the best.

## Dataset
Built into scikit-learn (`sklearn.datasets.load_iris`) — 150 samples, 4 numeric
features, 3 balanced classes. Also exported as `iris_dataset.csv`.

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python iris_classification.py
```

## Approach
1. Load data and run summary statistics / class balance checks.
2. EDA: boxplots per feature/species, pairplot, correlation heatmap.
3. Train/test split (80/20, stratified) + StandardScaler.
4. Train & compare: Logistic Regression, Decision Tree, Random Forest, SVM (RBF), KNN — with 5-fold cross-validation.
5. Detailed classification report + confusion matrix for the best model.

## Results
| Model | Test Accuracy | 5-Fold CV Accuracy |
|---|---|---|
| SVM (RBF kernel) | **0.967** | 0.967 |
| Logistic Regression | 0.933 | 0.958 |
| Decision Tree | 0.933 | 0.942 |
| KNN | 0.933 | 0.967 |
| Random Forest | 0.900 | 0.950 |

**Best model: SVM (RBF kernel)** — 96.7% test accuracy, near-perfect separation
of *setosa* and strong recall on *versicolor*/*virginica*.

## Outputs
- `iris_dataset.csv` — exported dataset
- `eda_boxplots.png`, `eda_pairplot.png`, `eda_correlation_heatmap.png`
- `confusion_matrix_best_model.png`
- `model_comparison.png`
