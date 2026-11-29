"""Запрашиваем факты о десяти фильмах без каталога и сравниваем с источником."""

import json
import os
import time
from pathlib import Path

from pydantic import BaseModel

from kino import make_client, request_model, write_log


class Fact(BaseModel):
    title: str
    year: int
    minutes: int


class Facts(BaseModel):
    films: list[Fact]


def main():
    client = make_client()
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    catalogue = json.loads(Path("films.json").read_text(encoding="utf-8"))
    films = catalogue[:5] + catalogue[-5:]
    titles = [film["title"] for film in films]
    prompt = (
        "Без поиска назови год и длительность в минутах каждого фильма, сохрани название: "
        + json.dumps(titles, ensure_ascii=False)
    )
    started = time.perf_counter()
    answer, completion, outcome = request_model(
        client, model, [{"role": "user", "content": prompt}], Facts
    )
    write_log(model, prompt, "memory", outcome, started, completion)
    if outcome != "ok":
        print("Опыт не завершён:", outcome)
        return 1
    facts_by_title = {film.title: film for film in answer.films}
    comparisons = []
    for film in films:
        fact = facts_by_title.get(film["title"])
        comparisons.append(
            {
                "title": film["title"],
                "expected": {k: film[k] for k in ("year", "minutes")},
                "actual": fact.model_dump() if fact else None,
                "differs": fact is None
                or fact.year != film["year"]
                or fact.minutes != film["minutes"],
            }
        )
    result = {
        "model": model,
        "compared": len(comparisons),
        "discrepancies": sum(row["differs"] for row in comparisons),
        "results": comparisons,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/memory.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
