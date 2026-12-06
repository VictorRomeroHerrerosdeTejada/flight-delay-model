"""Logistic regression trained with batch gradient descent, written from scratch with numpy.

Same interface as scikit-learn: fit, predict_proba, predict, coef_, intercept_.
"""
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class LogisticRegressionGD:
    """Binary logistic regression, optional L2 penalty (lam / 2) * ||w||^2 (intercept not penalized)."""

    def __init__(self, lr=0.5, n_iters=500, lam=0.0):
        self.lr = lr
        self.n_iters = n_iters
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xb = np.column_stack([np.ones(len(X)), X])
        w = np.zeros(Xb.shape[1])
        history = []

        for _ in range(self.n_iters):
            p = sigmoid(Xb @ w)
            history.append(log_loss(y, p))
            grad = Xb.T @ (p - y) / len(y)
            grad[1:] += self.lam * w[1:]          
            w = w - self.lr * grad

        self.intercept_ = w[0]
        self.coef_ = w[1:]
        self.loss_history_ = np.array(history)
        return self

    def predict_proba(self, X):
        """Two columns, like scikit-learn: P(y = 0) and P(y = 1)."""
        X = np.asarray(X, dtype=float)
        p = sigmoid(self.intercept_ + X @ self.coef_)
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)