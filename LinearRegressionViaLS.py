import numpy as np
from scipy.linalg import lstsq

# -------------------------------------------------
# Set up the data matrices
# X: [square footage, bedrooms, age]
# y: house prices (in $1000s)
# -------------------------------------------------
X = np.array([
    [2100, 3, 20],
    [2500, 4, 15],
    [1800, 2, 30],
    [2200, 3, 25]
], dtype=float)

y = np.array([
    460,
    540,
    330,
    400
], dtype=float)

# -------------------------------------------------
# Solve the least-squares problem X beta ≈ y
# -------------------------------------------------
beta, residuals, rank, s = lstsq(X, y)

print("Least-squares coefficients beta:")
print(f"  square footage weight = {beta[0]:.4f}")
print(f"  bedroom weight        = {beta[1]:.4f}")
print(f"  age weight            = {beta[2]:.4f}")
print()

# -------------------------------------------------
# Use the model to predict the price of a new house
# with 2400 sq ft, 3 bedrooms, and 20 years old
# -------------------------------------------------
x_new = np.array([2400, 3, 20], dtype=float)
pred_price = x_new @ beta   # inner product x_new · beta

print(f"Predicted price for 2400 sq ft, 3 bedrooms, 20 years old: "
      f"{pred_price:.2f} (in $1000s)")
print(f"That is approximately ${pred_price * 1000:.2f}.")

# -------------------------------------------------
# Check how well the model fits training data
# -------------------------------------------------
y_hat = X @ beta
print("\nFitted values on training data (in $1000s):")
print(y_hat)
print("True values (in $1000s):")
print(y)
