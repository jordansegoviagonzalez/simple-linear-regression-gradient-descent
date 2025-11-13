import numpy as np

def train_linear_regression(x, y, lr=0.01, epochs=1000):
    """
    Train a simple linear regression model using gradient descent.

    Parameters:
        x (array-like): Input feature values.
        y (array-like): Target values.
        lr (float): Learning rate (step size for gradient descent).
        epochs (int): Number of iterations to update parameters.

    Returns:
        m (float): Learned slope of the best-fit line.
        b (float): Learned intercept of the best-fit line.
    """

    # Convert input data to NumPy arrays for efficient numerical operations
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)

    # Initialize model parameters: m = slope, b = intercept
    m, b = 0.0, 0.0

    # Number of data points
    n = len(x)

    # Perform gradient descent for a fixed number of epochs
    for _ in range(epochs):
        # Forward pass: current predictions of the model
        y_pred = m * x + b

        # Error between predictions and true values
        error = y_pred - y

        # Compute gradients of the mean squared error loss w.r.t. m and b
        dm = (2 / n) * np.sum(error * x)   # gradient for slope
        db = (2 / n) * np.sum(error)       # gradient for intercept

        # Update parameters in the opposite direction of the gradient
        m -= lr * dm
        b -= lr * db

    # Return the learned parameters of the line: y = m*x + b
    return m, b
