# Simple Linear Regression (Gradient Descent)

This repo contains a minimal Python implementation of linear regression using gradient descent.

## Files

- `linear_regression.py`: Core implementation.
- `test_linear_regression.py`: Sample tests to verify the function.

## Usage

```python
from linear_regression import train_linear_regression

x = [1, 2, 3, 4, 5]
y = [3, 5, 7, 9, 11]
m, b = train_linear_regression(x, y)
print(f"Slope: {m}, Intercept: {b}")
