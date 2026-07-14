import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================================
# Load Auto MPG Dataset (No CSV Required)
# ==========================================================

df = sns.load_dataset("mpg")

# Remove rows with missing values
df = df.dropna()

print("First 5 Rows of Dataset:")
print(df.head())

# ==========================================================
# Select Feature and Target
# ==========================================================

X = df[["displacement"]]
y = df["mpg"]

# ==========================================================
# Split Dataset
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================================
# Linear Regression
# ==========================================================

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

y_pred_linear = linear_model.predict(X_test)

mse_linear = mean_squared_error(y_test, y_pred_linear)
r2_linear = r2_score(y_test, y_pred_linear)

print("\nLinear Regression")
print("---------------------------")
print("MSE :", mse_linear)
print("R2 Score :", r2_linear)

# ==========================================================
# Polynomial Regression
# ==========================================================

poly = PolynomialFeatures(degree=3)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

y_pred_poly = poly_model.predict(X_test_poly)

mse_poly = mean_squared_error(y_test, y_pred_poly)
r2_poly = r2_score(y_test, y_pred_poly)

print("\nPolynomial Regression")
print("---------------------------")
print("MSE :", mse_poly)
print("R2 Score :", r2_poly)

# ==========================================================
# Visualization
# ==========================================================

X_curve = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)

# Linear prediction
y_curve_linear = linear_model.predict(X_curve)

# Polynomial prediction
X_curve_poly = poly.transform(X_curve)
y_curve_poly = poly_model.predict(X_curve_poly)

plt.figure(figsize=(14,6))

# ---------------- Linear Regression ----------------

plt.subplot(1,2,1)

plt.scatter(X, y, color='blue', alpha=0.6, label='Data')

plt.plot(
    X_curve,
    y_curve_linear,
    color='red',
    linewidth=3,
    label='Linear Fit'
)

plt.xlabel("Engine Displacement")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Linear Regression")

plt.text(
    0.02,
    0.95,
    f"MSE = {mse_linear:.2f}\nR² = {r2_linear:.2f}",
    transform=plt.gca().transAxes,
    fontsize=10,
    bbox=dict(facecolor='white')
)

plt.legend()

# ---------------- Polynomial Regression ----------------

plt.subplot(1,2,2)

plt.scatter(X, y, color='green', alpha=0.6, label='Data')

plt.plot(
    X_curve,
    y_curve_poly,
    color='red',
    linewidth=3,
    label='Polynomial Fit'
)

plt.xlabel("Engine Displacement")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Polynomial Regression (Degree 3)")

plt.text(
    0.02,
    0.95,
    f"MSE = {mse_poly:.2f}\nR² = {r2_poly:.2f}",
    transform=plt.gca().transAxes,
    fontsize=10,
    bbox=dict(facecolor='white')
)

plt.legend()

plt.tight_layout()
plt.show()