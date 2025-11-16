import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt

Data = np.loadtxt("data.csv", delimiter=",", skiprows=1)

# --------------------------------------------------------
#  Compute the covariance matrix of the data
# --------------------------------------------------------
X = Data - Data.mean(axis=0)           
cov_matrix = np.cov(X, rowvar=False)   

print("Covariance matrix:")
print(cov_matrix)
print()

# --------------------------------------------------------
#  Eigenvalue decomposition on the covariance matrix
#  Use eigh because covariance matrix is symmetric.
# --------------------------------------------------------
eigvals, eigvecs = eigh(cov_matrix)

# eigh returns eigenvalues in ascending order.
# The principal component with the most variance is the one
# corresponding to the largest eigenvalue.
idx_sorted = np.argsort(eigvals)[::-1]  # indices of eigenvalues in descending order
eigvals = eigvals[idx_sorted]
eigvecs = eigvecs[:, idx_sorted]

print("Eigenvalues (variance explained by each component):")
print(eigvals)
print("\nEigenvectors (columns are principal components):")
print(eigvecs)
print()

# --------------------------------------------------------
# Identify principal components and their relation to variance
#    The first column of eigvecs is PC1, second is PC2.
# --------------------------------------------------------
pc1 = eigvecs[:, 0]   # principal component with the highest variance
pc2 = eigvecs[:, 1]

print("Principal Component 1 (PC1):", pc1)
print("Principal Component 2 (PC2):", pc2)
print()

# --------------------------------------------------------
# Reduce to 1D by projecting onto PC1
# --------------------------------------------------------
# 1D coordinates along PC1
proj_1d = X @ pc1 

# For visualization in 2D, project back to 2D space along PC1
X_proj = np.outer(proj_1d, pc1)  # shape (n_samples, 2)

# --------------------------------------------------------
# Plot original data and 1D projection
# --------------------------------------------------------
plt.figure(figsize=(8, 6))

# Original data
plt.scatter(X[:, 0], X[:, 1], alpha=0.6, label="Original data")

# Projected data
plt.scatter(X_proj[:, 0], X_proj[:, 1],
            marker='x', label="1D projection on PC1")

# Draw the PC1 direction as a line through the origin
scale = 3  # just for visualization length
pc1_line = np.vstack([-scale * pc1, scale * pc1])
plt.plot(pc1_line[:, 0], pc1_line[:, 1], linestyle='--',
         label="PC1 direction")

plt.axhline(0, linewidth=0.5)
plt.axvline(0, linewidth=0.5)
plt.xlabel("Height (standardized)")
plt.ylabel("Weight (standardized)")
plt.title("PCA: Original Data and 1D Projection onto PC1")
plt.legend()
plt.tight_layout()
plt.show()
