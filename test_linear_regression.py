from linear_regression import train_linear_regression

# Simple test for the train_linear_regression function.
# I used a small dataset that follows a linear pattern: y = 2x + 1

# Sample input data (features)
x = [1, 2, 3, 4, 5]

# Corresponding target values following y = 2x + 1
y = [3, 5, 7, 9, 11]

# Train the linear regression model using custom function
m, b = train_linear_regression(x, y)

# Print the learned parameters
print(f"Test Slope (m): {m:.2f}")
print(f"Test Intercept (b): {b:.2f}")
print(f"Predicted equation: y = {m:.2f}x + {b:.2f}")

# Expected result:
# m should be close to 2.00
# b should be close to 1.00
# This confirms that gradient descent found the correct line y = 2x + 1.
