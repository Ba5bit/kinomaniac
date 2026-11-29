"""Подготовка данных и индекса, подсчёт токенов и оценка поиска."""

import argparse
import json
from pathlib import Path


def count_tokens(films):
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    count = len(encoding.encode(json.dumps(films, ensure_ascii=False)))
    result = {
        "encoding": "o200k_base",
        "catalog_tokens": count,
        "films": len(films),
        "note": "Только каталог; API дополнительно учитывает инструкции, запрос и схему.",
    }
    print(json.dumps(result, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["catalog", "embeddings", "tokens", "recall"])
    arguments = parser.parse_args()
    if arguments.action == "catalog":
        from catalog import build

        build()
        return
    films = json.loads(Path("films_big.json").read_text(encoding="utf-8"))
    Path("reports").mkdir(exist_ok=True)
    if arguments.action == "tokens":
        result = count_tokens(films)
    elif arguments.action == "embeddings":
        from retrieval import build_index

        build_index(films)
        print("Веса и векторы готовы. Поиск работает локально.")
        return
    else:
        from kino import candidates

        queries = json.loads(Path("queries.json").read_text(encoding="utf-8"))
        rows = []
        for item in queries:
            expected_ids = set(map(str, item["expect"].get("must", [])))
            if expected_ids:
                candidate_ids = candidates(item["query"], films)
                rows.append(
                    {
                        "query": item["query"],
                        "hit": bool(expected_ids & set(map(str, candidate_ids))),
                        "ids": candidate_ids,
                    }
                )
        result = {
            "hits": sum(row["hit"] for row in rows),
            "total": len(rows),
            "recall_at_30": sum(row["hit"] for row in rows) / len(rows)
            if rows
            else None,
            "results": rows,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    Path(f"reports/{arguments.action}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
