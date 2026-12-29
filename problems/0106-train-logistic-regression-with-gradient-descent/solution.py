import numpy as np

def train_logreg(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int
) -> tuple[list[float], list[float]]:
    """
    Gradient-descent training algorithm for
    logistic regression, optimizing parameters
    with Binary Cross Entropy loss.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    # 1. Prepend a column of ones to X so bias is the first parameter
    ones = np.ones((X.shape[0], 1))
    X_b = np.hstack([ones, X])

    # 2. Initialise all parameters (bias + weights) to zero
    theta = np.zeros(X_b.shape[1])
    losses = []

    # 3. Full-batch gradient descent loop
    for _ in range(iterations):
        # Predict probabilities using sigmoid
        z = X_b @ theta
        y_hat = 1.0 / (1.0 + np.exp(-z))

        # Compute summed BCE loss BEFORE updating (clip for log safety)
        eps = 1e-15
        y_hat_clipped = np.clip(y_hat, eps, 1.0 - eps)
        loss = -np.sum(y * np.log(y_hat_clipped) + (1.0 - y) * np.log(1.0 - y_hat_clipped))
        losses.append(round(float(loss), 4))

        # Compute gradient and update parameters (no 1/N factor)
        grad = X_b.T @ (y_hat - y)
        theta = theta - learning_rate * grad

    # 4. Return rounded parameters (bias first) and losses
    coefficients = [round(float(c), 4) for c in theta]
    return (coefficients, losses)