"""слова и короткие фрагменты возле суммы"""

import re
from array import array
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit

from features import candidates, normalize


def tokens(text):
    return re.findall(r"[а-яa-z]+|#|\?|[₽$]", text)


def fragments(rows):
    for row in rows:
        messages = row["messages"]
        spans = list(candidates(messages))
        if not spans:
            continue
        texts = [normalize(t) for seller, t in messages]
        for j, text, match in spans:
            before = " ".join(s for s, (b, _) in zip(texts[:j], messages[:j]) if b)[-100:]
            after = " ".join(s for s, (b, _) in zip(texts[j + 1 :], messages[j + 1 :]) if b)[:100]
            left = normalize(text[: match.start()])[-60:]
            right = normalize(text[match.end() :])[:60]
            for k, s in enumerate((left + " @ " + right, before, after)):
                s = " ".join(tokens(s.replace("@", " деньги ")))
                s = " " + s + " "
                yield k, s


def text_matrix(splits, x, train):
    cols = array("i")
    ptr = [0]
    vocab = {}
    counts = Counter()
    for rows in splits.values():
        for k, s in fragments(rows):
            seen = set()
            for length in (3, 4):
                for i in range(len(s) - length + 1):
                    token = str(k) + s[i : i + length]
                    t = vocab.setdefault(token, len(vocab))
                    if t not in seen:
                        seen.add(t)
                        cols.append(t)
                        if len(ptr) <= train * 3:
                            counts[t] += 1
            ptr.append(len(cols))
    m = csr_matrix(
        (np.ones(len(cols), dtype=np.float32), np.asarray(cols), np.asarray(ptr)),
        shape=(len(ptr) - 1, len(vocab)),
    )
    parts = []
    for k in range(3):
        keep = [i for name, i in vocab.items() if name[0] == str(k) and counts[i] >= 8]
        block = m[k::3, keep]
        sizes = np.asarray(block.sum(axis=1)).ravel()
        parts.append(block.multiply(((sizes + 20) ** (-0.5))[:, None]) * (1.6 if k == 0 else 0.95))
    x = x.copy()
    x.data = np.minimum(1, x.data)
    return hstack([x * 0.13] + parts, format="csr", dtype=np.float32)


def linear(x, y, xp, strength=3.0):
    def loss(w):
        logits = x @ w[:-1] + w[-1]
        delta = expit(logits) - y
        cost = (np.logaddexp(0.0, logits).sum() - y @ logits) + w[:-1] @ w[:-1] * (0.5 / strength)
        grad = x.T @ delta + w[:-1] / strength
        return cost, np.r_[grad, delta.sum()]

    init = np.zeros(x.shape[1] + 1)
    init[-1] = -1.0
    res = minimize(
        loss, init, method="L-BFGS-B", jac=True, options={"maxiter": 80, "ftol": 1e-7, "maxcor": 6}
    )
    return expit(xp @ res.x[:-1] + res.x[-1])
