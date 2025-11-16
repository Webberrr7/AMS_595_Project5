import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# --------------------------------------------------------
# Problem setup
# f(X) = 1/2 * sum_{i,j} (X_ij - A_ij)^2
# grad f(X) = X - A
# X, A are in R^{100 x 50}
# --------------------------------------------------------

m, n = 100, 50
rng = np.random.default_rng(0)

# Initialize X and A with random values
A = rng.standard_normal((m, n))
X0 = rng.standard_normal((m, n))   # initial guess for X

def loss(x_flat):
    """Loss function f(X) = 0.5 * ||X - A||_F^2."""
    X = x_flat.reshape(m, n)
    diff = X - A
    return 0.5 * np.sum(diff ** 2)

def grad(x_flat):
    """Gradient of the loss: ∇f(X) = X - A, flattened."""
    X = x_flat.reshape(m, n)
    diff = X - A
    return diff.ravel()

# --------------------------------------------------------
# Track loss values over iterations
# --------------------------------------------------------
loss_history = []
threshold = 1e-6

class EarlyStop(Exception):
    """Custom exception used to stop optimization early."""
    pass

def callback(xk):
    """Callback called at each iteration; records loss and
    stops when the loss change is below the threshold."""
    current_loss = loss(xk)
    loss_history.append(current_loss)

    # Stop when change in loss between two consecutive
    # iterations is smaller than threshold
    if len(loss_history) > 1:
        if abs(loss_history[-1] - loss_history[-2]) < threshold:
            raise EarlyStop

# --------------------------------------------------------
# Implement gradient descent using scipy.optimize.minimize
# Stop when loss change < threshold or after 1000 iters
# --------------------------------------------------------
x0_flat = X0.ravel()

try:
    result = minimize(
        loss,
        x0_flat,
        jac=grad,
        method="CG",                 # Conjugate gradient
        callback=callback,
        options={"maxiter": 1000}    # max iterations
    )
except EarlyStop:
    print("Stopped early because loss change was below threshold.")

print(f"Number of recorded iterations: {len(loss_history)}")
print(f"Final loss value: {loss_history[-1]:.6e}")

# Reshape the final solution back to matrix form
X_opt = result.x.reshape(m, n) if hasattr(result, "x") else None

# --------------------------------------------------------
# Visualize the loss over iterations
# --------------------------------------------------------
plt.figure(figsize=(7, 5))
plt.plot(loss_history, marker="o", linewidth=1)
plt.xlabel("Iteration")
plt.ylabel("Loss f(X)")
plt.title("Gradient Descent: Loss vs. Iteration")
plt.grid(True)
plt.tight_layout()
plt.show()
