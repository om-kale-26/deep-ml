import numpy as np

def train_softmaxreg(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int
) -> tuple[list[list[float]], list[float]]:
    """
    Gradient-descent training algorithm
    for Softmax regression, optimizing
    parameters with Cross Entropy loss.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    N = X.shape[0]
    C = int(np.max(y)) + 1

    # 1. Prepend a column of ones to X for the bias term
    ones = np.ones((N, 1))
    X_b = np.hstack([ones, X])
    M = X_b.shape[1]

    # 2. One-hot encode labels -> shape (N, C)
    Y = np.zeros((N, C))
    Y[np.arange(N), y] = 1.0

    # 3. Initialise weight matrix to zeros -> shape (C, M)
    W = np.zeros((C, M))
    losses = []

    # 4. Full-batch gradient descent loop
    for _ in range(iterations):
        # Compute logits and numerically stable softmax probabilities
        Z = X_b @ W.T
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        probs = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

        # Compute summed Cross-Entropy loss BEFORE updating
        eps = 1e-15
        probs_clipped = np.clip(probs, eps, 1.0)
        loss = -np.sum(Y * np.log(probs_clipped))
        losses.append(round(float(loss), 4))

        # Compute sum-based gradient and update weights
        grad = (probs - Y).T @ X_b
        W = W - learning_rate * grad

    # 5. Return rounded C x M coefficients (bias first) and losses
    coefficients = [[round(float(val), 4) for val in row] for row in W]
    return (coefficients, losses)