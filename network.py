"""небольшая сеть поверх признаков ruBERT"""

import numpy as np
from scipy.special import expit

from context import HINTS
from features import candidates, normalize


def context_flags(splits):
    rows = []
    for chats in splits.values():
        for chat in chats:
            for _, text, match in candidates(chat["messages"]):
                left = normalize(text[: match.start()])[-45:]
                right = normalize(text[match.end() :])[:45]
                part = left + " @ " + right
                rows.append([bool(pattern.search(part)) for pattern in HINTS])
    return np.asarray(rows, dtype=np.float32)


def head(x, y, xp, seed, epochs=5, width=80):
    rng = np.random.default_rng(seed)
    n, m = x.shape
    w = rng.normal(size=(m, width)).astype(np.float32) * np.float32(1 / np.sqrt(m))
    b = np.zeros((1, width), np.float32)
    a = rng.normal(size=width).astype(np.float32) * np.float32(1 / np.sqrt(width))
    c = np.array([-1], dtype=np.float32)
    params = [w, b, a, c]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    outputs = []
    step = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, 256):
            ix = order[start : start + 256]
            inp = x[ix].copy()

            # dropout на входе и в скрытом слое
            inp *= (rng.random(inp.shape, dtype=np.float32) > 0.25) / 0.75
            hidden = np.maximum(0, inp @ w + b)
            mask = (rng.random(hidden.shape, dtype=np.float32) > 0.3).astype(np.float32) / 0.7
            delta = (expit((hidden * mask) @ a + c) - y[ix]).astype("f") / len(ix)
            grad = delta[:, None] * a * mask * (hidden > 0)
            grads = [
                inp.T @ grad,
                grad.sum(axis=0, keepdims=True),
                (hidden * mask).T @ delta,
                delta.sum(),
            ]

            # шаг adam
            step += 1
            lr = 0.0015 * (1 - 0.7 * epoch / epochs) * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for i, g in enumerate(grads):
                first[i] = 0.9 * first[i] + 0.1 * g
                second[i] = 0.999 * second[i] + 0.001 * g * g
                params[i] -= lr * first[i] / (np.sqrt(second[i]) + 1e-8)
        if epoch >= 2:
            outputs.append(expit(np.maximum(0, xp @ w + b) @ a + c))
    return np.array(outputs)


def predict(emb, numeric, y, train, test, seeds=(23, 61, 49)):
    matrix = np.hstack([emb, numeric])
    mean = matrix[train].mean(axis=0)
    scale = matrix[train].std(axis=0) + 0.005
    matrix -= mean
    matrix /= scale
    np.clip(matrix, -4, 4, out=matrix)
    matrix[:, emb.shape[1] :] *= 2.5
    estimates = [head(matrix[train], y[train], matrix[test], seed) for seed in seeds]
    return np.mean(estimates, axis=0).mean(axis=0)
