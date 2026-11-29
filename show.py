"""Сводка настоящих вызовов: исходы, этапы, токены и стоимость."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="calls.jsonl")
    arguments = parser.parse_args()
    groups = defaultdict(list)
    for line_number, line in enumerate(
        Path(arguments.path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Повреждена строка журнала {line_number}") from error
            groups[row["model"]].append(row)
    if not groups:
        print("Журнал пуст: реальные вызовы ещё не выполнены.")
    for model, rows in groups.items():
        print(model)
        print("Исходы по всем вызовам:", dict(Counter(row["outcome"] for row in rows)))
        print("Этапы:", dict(Counter(row.get("step", "choice") for row in rows)))
        print(
            "Выборы:",
            dict(
                Counter(row["outcome"] for row in rows if row.get("step") == "choice")
            ),
        )
        input_tokens = sum(row.get("usage", {}).get("prompt_tokens", 0) for row in rows)
        output_tokens = sum(
            row.get("usage", {}).get("completion_tokens", 0) for row in rows
        )
        print("Входные токены:", input_tokens)
        print("Выходные токены:", output_tokens)
        known_costs = [row["usd"] for row in rows if row.get("usd") is not None]
        print(
            "USD:",
            round(sum(known_costs), 6),
            f"(цена неизвестна для {len(rows) - len(known_costs)} вызовов)",
        )
        print("Чужие ID:", sum(len(row.get("rejected", [])) for row in rows))


if __name__ == "__main__":
    main()
