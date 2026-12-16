"""контекст суммы из ruBERT-tiny2"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request

import numpy as np
from scipy.special import ndtr, softmax

from features import MASK, candidates

REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
URL = f"https://huggingface.co/cointegrated/rubert-tiny2/resolve/{REVISION}/"
HASHES = {
    "tokenizer.json": "45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc",
    "model.safetensors": "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
}
TOPIC = {"Goods": "товар", "Transport": "машина", "Services": "услуга", "Realty": "квартира"}


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Контрольная сумма {path.name} не совпадает")


def prepare_weights(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, digest in HASHES.items():
        dest = folder / name
        if dest.exists():
            verify(dest, digest)
            continue
        print("Загрузка", name, flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / name
            with urllib.request.urlopen(URL + name, timeout=180) as src, path.open("wb") as file:
                shutil.copyfileobj(src, file)
            verify(path, digest)
            path.replace(dest)


def tokenizer(folder):
    vocab = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]

    @lru_cache(maxsize=60000)
    def pieces(word):
        if word in vocab:
            return (vocab[word],)
        if len(word) > 50:
            return (vocab["[UNK]"],)
        ids = []
        while word:
            prefix = "##" if ids else ""
            for end in range(len(word), 0, -1):
                token = vocab.get(prefix + word[:end])
                if token is not None:
                    break
            else:
                return (vocab["[UNK]"],)
            ids.append(token)
            word = word[end:]
        return tuple(ids)

    @lru_cache(maxsize=40000)
    def encode(text):
        return [p for w in re.findall(r"[^\W_]+|[^\w\s]", text) for p in pieces(w)]

    return encode


def sequences(splits, encode):
    # отмечаем сумму токеном mask
    cls, sep, mask = 2, 3, 4
    for rows in splits.values():
        for row in rows:
            messages = row["messages"]
            spans = list(candidates(messages))
            if not spans:
                continue
            texts = [MASK.sub(" ", t).strip() for _, t in messages]
            for j, text, match in spans:
                left = encode(text[: match.start()].replace("¤", " "))[-11:]
                right = encode(text[match.end() :].replace("¤", " "))[:11]
                price = encode(match[0])[:7]
                before = " ".join(t for t, (b, _) in zip(texts[:j], messages[:j]) if b)
                after = " ".join(t for t, (b, _) in zip(texts[j + 1 :], messages[j + 1 :]) if b)
                start = [cls] + encode(TOPIC[row["vertical"]]) + [sep] + left
                reply = encode(before[-80:])[-7:] + [sep] + encode(after[:90])[:9]
                yield start + [mask] + price + right + [sep] + reply + [sep], len(start)


def read_weights(path):
    # читаем только слои энкодера
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    weights = {}
    for key, info in header.items():
        if not key.startswith(("bert.embeddings.", "bert.encoder.")) or info["dtype"] != "F32":
            continue
        offset = size + 8 + info["data_offsets"][0]
        weights[key[5:]] = np.memmap(
            path, mode="r", dtype="float32", offset=offset, shape=tuple(info["shape"])
        )
    return weights


def forward(batch, weights):
    n = len(batch)
    length = max(len(ids) for ids, _ in batch)
    tokens = np.zeros((n, length), dtype=int)
    indices = []
    for i, (ids, marker) in enumerate(batch):
        tokens[i, : len(ids)] = ids
        indices.append(marker)
    mask = (tokens == 0)[:, None, None, :].astype(np.float32) * (-10000.0)
    x = (
        weights["embeddings.word_embeddings.weight"][tokens]
        + weights["embeddings.position_embeddings.weight"][:length]
        + weights["embeddings.token_type_embeddings.weight"][0]
    )

    def norm(x, name):
        x = x - x.mean(-1, keepdims=True)
        scale = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-12)
        return x * scale * weights[name + ".weight"] + weights[name + ".bias"]

    x = norm(x, "embeddings.LayerNorm")
    layers = []
    for j in range(3):
        prefix = f"encoder.layer.{j}."

        def linear(x, name):
            out = x.reshape(-1, x.shape[-1]) @ weights[prefix + name + ".weight"].T
            out += weights[prefix + name + ".bias"]
            return out.reshape(n, length, -1)

        def heads(mode):
            projected = linear(x, "attention.self." + mode)
            return projected.reshape(n, length, 12, 26).transpose(0, 2, 1, 3)

        scores = heads("query") @ heads("key").swapaxes(2, 3)
        attention = softmax(scores * np.float32(26 ** (-0.5)) + mask, axis=-1)
        h = (attention @ heads("value")).transpose(0, 2, 1, 3).reshape(n, length, 312)
        x = norm(x + linear(h, "attention.output.dense"), prefix + "attention.output.LayerNorm")
        h = linear(x, "intermediate.dense")
        h *= ndtr(h)
        x = norm(x + linear(h, "output.dense"), prefix + "output.LayerNorm")

        # берём mask и cls из двух последних слоёв
        if j > 0:
            layers.extend([x[np.arange(n), indices], x[:, 0]])
    return np.hstack(layers)


def embeddings(splits, folder):
    prepare_weights(folder)
    samples = list(sequences(splits, tokenizer(folder)))
    weights = read_weights(folder / "model.safetensors")
    order = sorted(range(len(samples)), key=lambda i: len(samples[i][0]))
    result = np.empty((len(samples), 4 * 312), dtype=np.float32)
    for start in range(0, len(samples), 96):
        part = order[start : start + 96]
        result[part] = forward([samples[i] for i in part], weights)
        if start % 6144 == 0:
            print("Обработано сумм", start + len(part), "из", len(samples), flush=True)
    return result
