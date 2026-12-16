import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from array import array
from collections import Counter

import lightgbm as lgb
import numpy as np
from scipy.sparse import csr_matrix

from features import features


def design_matrix(splits):
    keys = {}
    counts = Counter()
    cols, data = array("i"), array("f")
    ptr = [0]
    meta, y = [], []
    cuts = [0]
    for part, rows in splits.items():
        for i, row in enumerate(rows):
            for surface, j, attrs in features(row["vertical"], row["messages"]):
                meta.append((i, j, surface))
                y.append(int(surface == row.get("target")))
                for key, value in attrs.items():
                    if not value:
                        continue
                    idx = keys.setdefault(key, len(keys))
                    if part == "train":
                        counts[idx] += 1
                    cols.append(idx)
                    data.append(value)
                ptr.append(len(cols))
        cuts.append(len(y))
        print(part, len(rows), "диалогов", cuts[-1] - cuts[-2], "сумм", flush=True)
    keep = [i for i in range(len(keys)) if counts[i] >= 10]
    matrix = csr_matrix(
        (np.asarray(data), np.asarray(cols), np.asarray(ptr)), shape=(len(y), len(keys))
    )[:, keep]
    matrix.sort_indices()
    names = list(keys)
    dense_cols = [
        k
        for k, i in enumerate(keep)
        if names[i].startswith(("vert", "punc", "digit", "cur", "intent", "zz"))
        or names[i].islower()
        and names[i].replace("_", "").isalpha()
    ]
    return matrix, np.asarray(y, dtype=np.int32), meta, cuts, dense_cols


def trees(x, y, xp, seeds=(0, 1, 2)):
    dataset = lgb.Dataset(x, label=y, params={"max_bin": 63})
    scores = []
    for seed in seeds:
        params = dict(
            objective="binary",
            verbosity=-1,
            learning_rate=0.067,
            num_leaves=(21, 31, 25)[seed % 3],
            min_data_in_leaf=14,
            lambda_l2=1.6,
            feature_fraction=0.73,
            bagging_fraction=0.86,
            bagging_freq=1,
            seed=seed,
            num_threads=4,
            max_bin=63,
            deterministic=True,
            force_col_wise=True,
        )
        model = lgb.train(params, dataset, num_boost_round=180)
        scores.append(model.predict(xp, num_threads=4))
    return np.mean(scores, axis=0)


def rank_candidates(meta, scores, size):
    ranked = [[] for _ in range(size)]
    for (i, j, surface), score in zip(meta, scores, strict=True):
        ranked[i].append((round(float(score), 6), j, surface))
    for options in ranked:
        options.sort(reverse=True)
    return ranked


def select(ranked, threshold):
    return [
        options[0][2] if options and options[0][0] >= threshold else "NONE" for options in ranked
    ]
