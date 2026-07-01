# Supervised Learning Algorithms: Summary Report

This report outlines the underlying principles, core assumptions, and ideal use cases for three foundational supervised learning algorithms implemented in this module.

## 1. Linear Regression
* **Underlying Principle:** A statistical method that models the relationship between a dependent variable (target) and one or more independent variables (features) by fitting a linear equation (a straight line or hyperplane) to observed data. 
* **Core Assumptions:**
  * **Linearity:** The relationship between features and the target is linear.
  * **Homoscedasticity:** The variance of residual errors is constant across all levels of the independent variables.
  * **Independence:** Observations are independent of each other (no severe multicollinearity).
* **Ideal Applications:** Predicting continuous, numeric outcomes. Examples include forecasting monthly sales revenue, estimating real estate prices based on square footage, or predicting temperature trends.

## 2. Logistic Regression
* **Underlying Principle:** Despite its name, this is a *classification* algorithm. It measures the relationship between the categorical dependent variable and one or more independent variables by estimating probabilities using a logistic (sigmoid) function. The output is a probability value between 0 and 1, which is then mapped to a discrete class based on a threshold (usually 0.5).
* **Core Assumptions:**
  * **Binary Outcome:** The target variable must be binary (in basic Logistic Regression), though it can be extended to multiclass (Multinomial).
  * **Low Multicollinearity:** Independent variables should not be highly correlated with each other.
  * **Linearity of Independent Variables and Log-Odds:** The features must have a linear relationship with the log-odds of the outcome.
* **Ideal Applications:** Binary classification tasks. Examples include email spam detection (Spam/Not Spam), credit card fraud detection, and medical diagnostics (Malignant/Benign).

## 3. Decision Trees
* **Underlying Principle:** A non-parametric supervised learning method that splits the data into branches based on feature values. At each node, the algorithm selects the feature that best separates the data according to a specific metric (like Gini Impurity or Information Gain). This process repeats until the tree reaches a terminal leaf node, representing the final prediction.
* **Core Assumptions:**
  * **No Formal Distribution Assumptions:** Unlike linear models, decision trees do not assume linearity, normality, or homoscedasticity. They are highly flexible and can map complex, non-linear relationships.
* **Ideal Applications:** Both classification and regression tasks, particularly when the dataset contains complex interactions between features or a mix of categorical and numerical data. Examples include loan approval routing, customer churn prediction, and dynamic pricing models.