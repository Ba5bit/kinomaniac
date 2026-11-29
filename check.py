"""Прогоны настоящих моделей и проверка качества рекомендаций."""

import argparse
import contextlib
import io
import json
import os
import time
from collections import Counter
from pathlib import Path

from kino import Filters, make_client, matches, pick, pick_big, pick_full


def evaluate(outcome, ids, expect, films):
    """Проверяем ответ независимо от условий, извлечённых самой моделью."""
    selected_ids = {str(film_id) for film_id in ids}
    films_by_id = {str(film["id"]): film for film in films}
    expected_outcome = "no_match" if expect.get("no_match") else "ok"
    required_ids = {str(film_id) for film_id in expect.get("must", [])}
    forbidden_ids = {str(film_id) for film_id in expect.get("forbid", [])}
    constraints = Filters.model_validate(expect.get("filters", {}))
    violations = []

    for film_id in ids:
        film = films_by_id.get(str(film_id))
        if film is None or not matches(film, constraints):
            violations.append(film_id)

    has_required_film = not required_ids or bool(selected_ids & required_ids)
    has_forbidden_film = bool(selected_ids & forbidden_ids)
    passed = (
        outcome == expected_outcome
        and has_required_film
        and not has_forbidden_film
        and not violations
    )
    return passed, violations


def summarize_results(results, journal):
    """Считаем качество по запросам, токены и стоимость — по вызовам API."""
    passed_count = sum(result["passed"] for result in results)
    total_cost = 0.0
    for entry in journal:
        if entry.get("usd") is None:
            total_cost = None
            break
        total_cost += entry["usd"]
    if not journal:
        total_cost = None

    return {
        "outcomes": dict(Counter(result["outcome"] for result in results)),
        "passed": passed_count,
        "total": len(results),
        "pass_rate": passed_count / len(results),
        "foreign_ids": sum(len(entry.get("rejected", [])) for entry in journal),
        "violations": sum(len(result["violations"]) for result in results),
        "prompt_tokens": sum(
            entry.get("usage", {}).get("prompt_tokens", 0) for entry in journal
        ),
        "completion_tokens": sum(
            entry.get("usage", {}).get("completion_tokens", 0) for entry in journal
        ),
        "seconds": sum(result["seconds"] for result in results),
        "usd": total_cost,
    }


def run_suite(client, model, films, queries, mode, repeats):
    selection_function = {"small": pick, "big": pick_big, "full": pick_full}[mode]
    results = []
    for repeat in range(repeats):
        for item in queries:
            start = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                outcome, ids = selection_function(client, model, item["query"], films)
            passed, violations = evaluate(outcome, ids, item["expect"], films)
            row = {
                "model": model,
                "mode": mode,
                "repeat": repeat + 1,
                "query": item["query"],
                "outcome": outcome,
                "ids": ids,
                "passed": passed,
                "violations": violations,
                "seconds": round(time.perf_counter() - start, 4),
            }
            results.append(row)
            print(
                f"{repeat + 1}: {'PASS' if passed else 'FAIL'} {outcome}: {item['query']}"
            )
            if outcome == "no_connection" or outcome.startswith("error_"):
                print("Прогон остановлен из-за ошибки API. Частичный отчёт сохранится.")
                return results
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=["small", "big", "full"], default="small")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Проверить только первые N запросов")
    parser.add_argument("--output", default="reports/evaluation.json")
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        parser.error("Количество повторов должно быть положительным")
    if arguments.limit is not None and arguments.limit < 1:
        parser.error("Количество запросов должно быть положительным")
    client = make_client()
    model = arguments.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    catalogue_path = Path(
        "films.json" if arguments.mode == "small" else "films_big.json"
    )
    films = json.loads(catalogue_path.read_text(encoding="utf-8"))
    queries = json.loads(Path("queries.json").read_text(encoding="utf-8"))
    if arguments.limit is not None:
        queries = queries[:arguments.limit]
    # Считаем токены до первого платного вызова, включая режим полного каталога.
    from prepare import count_tokens

    count_tokens(films)
    journal_path = Path(os.getenv("KINO_LOG", "calls.jsonl"))
    previous_line_count = 0
    if journal_path.exists():
        previous_line_count = len(journal_path.read_text(encoding="utf-8").splitlines())
    rows = run_suite(client, model, films, queries, arguments.mode, arguments.repeats)
    new_lines = journal_path.read_text(encoding="utf-8").splitlines()[
        previous_line_count:
    ]
    journal = []
    for line in new_lines:
        if line.strip():
            journal.append(json.loads(line))
    summary = summarize_results(rows, journal)
    path = Path(arguments.output)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(
            {
                "model": model,
                "mode": arguments.mode,
                "repeats": arguments.repeats,
                "completed": len(rows) == len(queries) * arguments.repeats,
                "planned_cases": len(queries) * arguments.repeats,
                "summary": summary,
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
