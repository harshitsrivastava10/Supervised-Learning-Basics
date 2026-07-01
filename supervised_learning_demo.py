import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report

print("==================================================")
print("1. LINEAR REGRESSION DEMO (Continuous Prediction)")
print("==================================================")
# Using the Diabetes dataset to predict disease progression (a continuous number)
diabetes = load_diabetes()
X_lin, y_lin = diabetes.data, diabetes.target
X_train_lin, X_test_lin, y_train_lin, y_test_lin = train_test_split(X_lin, y_lin, test_size=0.2, random_state=42)

# Train and Evaluate
lin_reg = LinearRegression()
lin_reg.fit(X_train_lin, y_train_lin)
y_pred_lin = lin_reg.predict(X_test_lin)

print(f"Mean Squared Error (MSE): {mean_squared_error(y_test_lin, y_pred_lin):.2f}")
print(f"R2 Score: {r2_score(y_test_lin, y_pred_lin):.4f}\n")


print("==================================================")
print("2. LOGISTIC REGRESSION DEMO (Binary Classification)")
print("==================================================")
# Using the Breast Cancer dataset to predict Malignant vs Benign (Categorical)
cancer = load_breast_cancer()
X_clf, y_clf = cancer.data, cancer.target
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

# Train and Evaluate (max_iter increased to ensure convergence)
log_reg = LogisticRegression(max_iter=10000, random_state=42)
log_reg.fit(X_train_clf, y_train_clf)
y_pred_log = log_reg.predict(X_test_clf)

print(f"Accuracy: {accuracy_score(y_test_clf, y_pred_log) * 100:.2f}%")
print("Classification Report:\n", classification_report(y_test_clf, y_pred_log, target_names=cancer.target_names))


print("==================================================")
print("3. DECISION TREE DEMO (Non-Linear Classification)")
print("==================================================")
# Using the same Breast Cancer dataset to compare against Logistic Regression
tree_clf = DecisionTreeClassifier(random_state=42, max_depth=5)
tree_clf.fit(X_train_clf, y_train_clf)
y_pred_tree = tree_clf.predict(X_test_clf)

print(f"Accuracy: {accuracy_score(y_test_clf, y_pred_tree) * 100:.2f}%")
print("Classification Report:\n", classification_report(y_test_clf, y_pred_tree, target_names=cancer.target_names))