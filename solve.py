"""проверка на val и прогноз на test"""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean
import zipfile

from model import design_matrix, rank_candidates, select, trees
from encoder import embeddings
from network import predict, context_flags
from linear import linear, text_matrix
import numpy as np

SPLITS = ("train", "val", "test")
VERTICALS = ("Goods", "Transport", "Realty", "Services")
csv.field_size_limit(2**26)


def read_split(raw, split):
    with io.StringIO(raw.decode("utf-8-sig"), newline="") as stream:
        result = []
        for record in csv.DictReader(stream, strict=True):
            messages = json.loads(record.pop("payload"))
            record["messages"] = [(m["side"], m["text"]) for m in messages]
            if record["vertical"] not in VERTICALS or not record["chat_id"]:
                raise ValueError(f"{split} содержит неизвестную категорию или пустой ID")
            if split != "test" and not record.get("target"):
                raise ValueError(f"В {split} отсутствует разметка")
            result.append(record)
    if split != "train" and len({r["chat_id"] for r in result}) != len(result):
        raise ValueError(f"Повторяющийся chat_id в {split}")
    return result


def read_data(path):
    if path.is_dir():
        raw = {s: (path / f"{s}.csv").read_bytes() for s in SPLITS}
    else:
        with zipfile.ZipFile(path) as archive:
            raw = {s: archive.read(f"{s}.csv") for s in SPLITS}
    return {s: read_split(raw[s], s) for s in SPLITS}


def evaluate(rows, predictions, verbose=False):
    """макро-f1 по точным совпадениям цен"""
    pairs = list(zip(rows, predictions, strict=True))
    scores = []
    if verbose:
        print(f"{'Категория':<14}{'P':>6}{'T':>6}{'C':>6}{'F1':>12}")
    for vertical in VERTICALS:
        subset = [(price, row["target"]) for row, price in pairs if row["vertical"] == vertical]
        p = sum(price != "NONE" for price, _ in subset)
        t = sum(target != "NONE" for _, target in subset)
        c = sum(price == target and target != "NONE" for price, target in subset)
        if p + t == 0:
            raise ValueError(f"Для {vertical} метрика не определена")
        score = 2 * c / (p + t)
        scores.append(score)
        if verbose:
            print(f"{vertical:<14}{p:>6}{t:>6}{c:>6}{score:>12.6f}")
    return mean(scores)


def write_csv(path, rows, predictions):
    seen = set()
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(["chat_id", "target_price"])
    for row, price in zip(rows, predictions, strict=True):
        cid = row["chat_id"]
        if cid in seen or not cid:
            raise ValueError(f"Ошибка идентификатора {cid!r}")
        seen.add(cid)
        if not price or price != price.strip() or price.endswith("?"):
            raise ValueError(f"Неверный формат цены для {cid}")
        if price != "NONE" and not any(
            seller is False and price in text for seller, text in row["messages"]
        ):
            raise ValueError(f"Цена для {cid} отсутствует в репликах покупателя")
        writer.writerow([cid, price])
    content = buffer.getvalue().encode("utf-8")
    path.write_bytes(content)
    print(f"{path}   Строк {len(seen)}, цен {len(seen) - predictions.count('NONE')}")


def choose_price(rows, ranked):
    guesses = []
    for row, options in zip(rows, ranked, strict=True):
        threshold = 0.30 if row["vertical"] == "Services" else 0.375
        guesses.append(options[0][2] if options and options[0][0] >= threshold else "NONE")
    return guesses


def ensemble(inputs, train, test, quick=False):
    matrix, y, grams, embedding, dense = inputs
    print("Обучаю LightGBM", flush=True)
    lgb = trees(matrix[train], y[train], matrix[test], seeds=(0, 1) if quick else (0, 1, 2))
    print("Обучаю модель на фрагментах слов", flush=True)
    lr = linear(grams[train], y[train], grams[test])
    print("Обучаю сеть на признаках из текста", flush=True)
    neural = predict(embedding, dense, y, train, test, seeds=(23,) if quick else (23, 61, 49))
    return 0.6 * (0.65 * lgb + 0.35 * lr) + 0.4 * neural


def cross_validate(rows, inputs, meta):
    # один чат целиком попадает в одну часть
    keys = [r["chat_id"] for r in rows]
    groups = {key: i for i, key in enumerate(sorted(set(keys), key=lambda s: (len(s), s)))}
    ids = np.random.default_rng(42).permutation(len(groups)) % 4
    folds = np.asarray([ids[groups[keys[i]]] for i, _, _ in meta])
    scores = np.empty(len(meta))
    for k in range(4):
        print(f"Часть {k + 1} из 4", flush=True)
        test = np.flatnonzero(folds == k)
        scores[test] = ensemble(inputs, np.flatnonzero(folds != k), test, quick=True)
    ranked = rank_candidates(meta, scores, len(rows))
    for threshold in (0.25, 0.30, 0.35, 0.375, 0.40, 0.45):
        print(f"Общий порог {threshold}")
        evaluate(rows, select(ranked, threshold), True)
    score = evaluate(rows, choose_price(rows, ranked), True)
    print(f"Макро-F1 на четырёх частях train = {score:.6f}")


def run(data, embedding, out, cv=False):
    out.mkdir(exist_ok=True, parents=True)
    matrix, y, meta, cuts, dense_cols = design_matrix(data)
    if len(embedding) != len(meta):
        raise ValueError("Разное число сумм и векторов")
    grams = text_matrix(data, matrix, cuts[1])
    dense = np.hstack([matrix[:, dense_cols].toarray(), context_flags(data)])
    inputs = matrix, y, grams, embedding, dense
    if cv:
        cross_validate(data["train"], inputs, meta[: cuts[1]])

    for part, start, stop in [("val", cuts[1], cuts[2]), ("test", cuts[2], cuts[3])]:
        rows = data[part]
        scores = ensemble(inputs, slice(0, start), slice(start, stop))
        ranked = rank_candidates(meta[start:stop], scores, len(rows))
        predictions = choose_price(rows, ranked)
        if part == "val":
            score = evaluate(rows, predictions, verbose=True)
            print(f"Макро-F1 на val.csv = {score:.6f}")
            write_csv(out / "val_predictions.csv", rows, predictions)
        else:
            write_csv(out / "answer.csv", rows, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="ZIP или папка с тремя CSV")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--weights", type=Path, default=Path("weights"), help="Папка для ruBERT")
    parser.add_argument(
        "--cv", action="store_true", help="Дополнительно проверить на 4 частях train"
    )
    args = parser.parse_args()
    data = read_data(args.data)
    emb = embeddings(data, args.weights)
    run(data, emb, args.out, args.cv)


if __name__ == "__main__":
    main()
