import numpy as np


class Standardizer:
    """Zero mean, unit variance. Fit on training rows only."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd == 0, 1.0, sd)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class LogisticModel:
    """L2-regularised logistic regression, full-batch gradient descent."""

    def __init__(self, lr=0.3, epochs=800, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        n, d = X.shape
        self.w_ = np.zeros(d)
        self.b_ = 0.0
        self.history_ = []
        for _ in range(self.epochs):
            p = _sigmoid(X @ self.w_ + self.b_)
            gw = X.T @ (p - y) / n + self.l2 * self.w_
            gb = (p - y).mean()
            self.w_ -= self.lr * gw
            self.b_ -= self.lr * gb
            self.history_.append(float(-np.mean(
                y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
        return self

    def predict_proba(self, X):
        return _sigmoid(X @ self.w_ + self.b_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class MajorityBaseline:
    """Always predicts the most common training label."""

    def fit(self, X, y):
        self.rate_ = float(np.mean(y))
        self.label_ = int(self.rate_ >= 0.5)
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate_)

    def predict(self, X, threshold=0.5):
        return np.full(len(X), self.label_, dtype=int)
