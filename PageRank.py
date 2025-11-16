import numpy as np
from scipy.linalg import eig

# -------------------------------------------
# Define the given transition matrix M
# Columns = "from page", rows = "to page"
# -------------------------------------------
M = np.array([
    [0.0,   0.0,  0.5, 0.0],
    [1.0/3, 0.0,  0.0, 0.5],
    [1.0/3, 0.5,  0.0, 0.5],
    [1.0/3, 0.5,  0.5, 0.0]
])

n = M.shape[0]

# -------------------------------------------
# Use scipy.linalg.eig to compute the dominant eigenvector
# -------------------------------------------
vals, vecs = eig(M)

# Extract the eigenvector associated with the largest eigenvalue
idx_dom = np.argmax(np.real(vals))
v_dom = np.real(vecs[:, idx_dom])

# Ensure non-negative direction
v_dom[v_dom < 0] *= -1

# Normalize so that the sum is 1
pagerank_eig = v_dom / np.sum(v_dom)

print("PageRank from eig():")
for i, score in enumerate(pagerank_eig, start=1):
    print(f"Page {i}: {score:.6f}")
print()

# -------------------------------------------
# Power iteration starting from a vector of ones
# -------------------------------------------
v = np.ones(n) / n   # Initial rank vector
tol = 1e-10
max_iter = 10000

for k in range(max_iter):
    v_new = M @ v
    # Normalize to keep vector well-scaled
    v_new = v_new / np.sum(v_new)
    if np.linalg.norm(v_new - v, 1) < tol:
        v = v_new
        print(f"Power method converged in {k+1} iterations.")
        break
    v = v_new
else:
    print("Power method did not converge within max_iter.")

pagerank_iter = v

print("\nPageRank from power iteration:")
for i, score in enumerate(pagerank_iter, start=1):
    print(f"Page {i}: {score:.6f}")

# -------------------------------------------
# Determine which page has the highest PageRank
# -------------------------------------------
best_page = int(np.argmax(pagerank_iter)) + 1
print(f"\nHighest ranked page: Page {best_page}")
