"""NumPy MLP classifier from scratch: standardisation, ReLU hidden layers,
softmax cross-entropy, Adam, L2 weight decay, balanced class weights."""
from __future__ import annotations

import numpy as np


class MLPClassifier:
    def __init__(self, n_features: int, n_classes: int = 5,
                 hidden: tuple[int, ...] = (64, 32), lr: float = 0.008,
                 l2: float = 1e-4, seed: int = 42):
        rng = np.random.default_rng(seed)
        sizes = [n_features, *hidden, n_classes]
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.weights.append(
                rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.lr, self.l2 = lr, l2
        self.mean_ = np.zeros(n_features)
        self.std_ = np.ones(n_features)
        self.history_: list[dict] = []

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _forward(self, x: np.ndarray):
        activations, pre = [x], []
        h = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ w + b
            pre.append(z)
            h = np.maximum(z, 0.0)
            activations.append(h)
        logits = h @ self.weights[-1] + self.biases[-1]
        return logits, activations, pre

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 160,
            batch_size: int = 64, seed: int = 42) -> "MLPClassifier":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        self.mean_, self.std_ = x.mean(axis=0), x.std(axis=0) + 1e-9
        xs = (x - self.mean_) / self.std_
        n, n_classes = len(y), self.weights[-1].shape[1]
        counts = np.bincount(y, minlength=n_classes).astype(float)
        class_weight = n / (n_classes * np.maximum(counts, 1.0))
        sample_weight = class_weight[y]
        rng = np.random.default_rng(seed)
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        step = 0
        for epoch in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb, yb, wb = xs[idx], y[idx], sample_weight[idx]
                logits, acts, pre = self._forward(xb)
                probs = self._softmax(logits)
                grad = probs.copy()
                grad[np.arange(len(idx)), yb] -= 1.0
                grad *= (wb / wb.sum())[:, None]
                grads_w: list[np.ndarray] = [None] * len(self.weights)  # type: ignore
                grads_b: list[np.ndarray] = [None] * len(self.biases)  # type: ignore
                delta = grad
                for layer in range(len(self.weights) - 1, -1, -1):
                    grads_w[layer] = acts[layer].T @ delta \
                        + self.l2 * self.weights[layer]
                    grads_b[layer] = delta.sum(axis=0)
                    if layer > 0:
                        delta = (delta @ self.weights[layer].T) \
                            * (pre[layer - 1] > 0)
                step += 1
                for i in range(len(self.weights)):
                    for params, grads, m, v in (
                            (self.weights, grads_w, m_w, v_w),
                            (self.biases, grads_b, m_b, v_b)):
                        m[i] = 0.9 * m[i] + 0.1 * grads[i]
                        v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                        m_hat = m[i] / (1 - 0.9 ** step)
                        v_hat = v[i] / (1 - 0.999 ** step)
                        params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            if epoch % 10 == 0 or epoch == epochs - 1:
                probs = self.predict_proba(x)
                loss = -np.log(np.maximum(
                    probs[np.arange(n), y], 1e-12)).mean()
                acc = float(np.mean(probs.argmax(axis=1) == y))
                self.history_.append({"epoch": epoch, "loss": float(loss),
                                      "train_accuracy": acc})
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xs = (np.asarray(x, dtype=float) - self.mean_) / self.std_
        logits, _, _ = self._forward(xs)
        return self._softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)
