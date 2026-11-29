"""Локальный поиск: текст -> вектор -> 30 самых близких фильмов."""

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = "intfloat/multilingual-e5-small"
INDEX = Path("retrieval_index.npz")


@lru_cache(maxsize=1)
def encoder():
    # Загружаем тяжёлую библиотеку только при поиске.
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    return tokenizer, model


def encode(texts):
    """Среднее векторов слов даёт вектор текста. Модель работает на CPU."""
    import torch

    tokenizer, model = encoder()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            batch = tokenizer(
                texts[start : start + 32],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            word_vectors = model(**batch).last_hidden_state
            # Не учитываем пустые позиции, добавленные padding.
            mask = batch["attention_mask"].unsqueeze(-1)
            text_vectors = (word_vectors * mask).sum(dim=1) / mask.sum(dim=1)
            vectors.append(torch.nn.functional.normalize(text_vectors, dim=1))
    return torch.cat(vectors).numpy()


def document(film):
    return "passage: " + " | ".join(
        [
            film["title"],
            str(film["year"]),
            " ".join(film["genres"]),
            " ".join(film["countries"]),
            " ".join(film["languages"]),
            film["description"],
        ]
    )


def build_index(films):
    """Один файл: модель, ID, исходные тексты и их векторы."""
    texts = [document(film) for film in films]
    np.savez_compressed(
        INDEX,
        model=MODEL,
        ids=[str(film["id"]) for film in films],
        texts=texts,
        vectors=encode(texts),
    )


def vectors(films):
    if not INDEX.exists():
        raise RuntimeError("Сначала создай индекс: uv run prepare.py embeddings")
    with np.load(INDEX, allow_pickle=False) as index:
        positions = {
            film_id: row_index for row_index, film_id in enumerate(index["ids"])
        }
        texts = index["texts"]
        model = str(index["model"])
        rows = []
        for film in films:
            row_index = positions.get(str(film["id"]))
            if (
                row_index is None
                or texts[row_index] != document(film)
                or model != MODEL
            ):
                raise RuntimeError(
                    "Каталог изменился. Пересоздай индекс: uv run prepare.py embeddings"
                )
            rows.append(row_index)
        # После фильтров выбираем строки готового индекса, без пересчёта векторов.
        return index["vectors"][rows]


def retrieve(query, films, k=30):
    if k <= 0 or not films:
        return []
    matrix = vectors(films)
    query_vector = encode(["query: " + query])[0]
    # Для нормализованных векторов скалярное произведение даёт косинусную близость.
    scores = matrix @ query_vector
    ranked = np.argsort(-scores, kind="stable")[: min(k, 30)]
    return [films[row_index]["id"] for row_index in ranked]
