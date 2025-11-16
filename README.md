# AMS 595 Python Project 5

## PageRank, PCA, Linear Regression & Gradient Descent

This project implements four core machine-learning and numerical-optimization tasks:

1. **PageRank computation**
2. **Principal Component Analysis (PCA)**
3. **Linear regression via least squares**
4. **Gradient descent for matrix optimization**

---

## Project Files

| File | Description |
|------|-------------|
| `PageRank.py` | Computes PageRank using eigenvectors and power iteration |
| `DimensionalityReduction.py` | Performs PCA and projects data onto PC1 |
| `LinearRegressionViaLS.py` | Solves least-squares model and predicts house prices |
| `GradientDescent.py` | Minimizes matrix loss using gradient descent and tracks loss |

---

## PageRank

- Used `scipy.linalg.eig` for dominant eigenvector  
- Used power iteration until convergence  
- Final ranks: Page 3 and Page 4 highest  
- Output: normalized PageRank vector

---

## PCA

- Input: standardized height–weight data
- Covariance matrix computed, eigenvalues/eigenvectors from `eigh`  
- PC1 captures the most variance  
- Plotted original points + 1D projection  
- Output figure: `PCA.png`

---

## Linear Regression

- Model: price = β₁·sqft + β₂·bed + β₃·age  
- Solved with `lstsq`  
- Predicted price for (2400 sq ft, 3 beds, age 20): **\$1.44875M**  
- Included fitted values for training data

---

## Gradient Descent

- Loss: \(f(X)=\frac12\|X-A\|_F^2\)  
- Gradient: \(X-A\)  
- Implemented with `scipy.optimize.minimize` + callback  
- Early stopping when loss difference < \(10^{-6}\)  
- Converged in 2 iterations  
- Output figure: `Gradient_Descent.png`

---

## Requirements

Install dependencies:

```bash
pip install numpy scipy matplotlib pandas

```
---

##  Usage

- python PageRank.py
- python DimensionalityReduction.py
- python LinearRegressionViaLS.py
- python GradientDescent.py
