"""Один CSV -> проверяемые каталоги Common и Epic."""

import ast
import csv
import json
from datetime import date
from pathlib import Path

from babel import Locale

SOURCE = "https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset"
GENRES = {
    "Drama": "драма",
    "Comedy": "комедия",
    "Thriller": "триллер",
    "Crime": "криминал",
    "Action": "боевик",
    "Romance": "мелодрама",
    "Horror": "ужасы",
    "Science Fiction": "фантастика",
    "Fantasy": "фэнтези",
    "Family": "семейный",
    "Animation": "мультфильм",
    "Documentary": "документальный",
    "History": "исторический",
    "War": "военный",
    "Western": "вестерн",
    "Music": "музыкальный",
    "Adventure": "приключения",
    "Mystery": "детектив",
    "TV Movie": "телефильм",
}


def save(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def convert(row, locale):
    """Читаем факты из строки источника; неполные строки пропускаем."""
    try:
        year = date.fromisoformat(row["release_date"]).year
        minutes = float(row["runtime"])
        genres = [GENRES[x["name"]] for x in ast.literal_eval(row["genres"])]
        countries = [
            locale.territories[x["iso_3166_1"]]
            for x in ast.literal_eval(row["production_countries"])
        ]
        languages = [
            locale.languages[x["iso_639_1"]]
            for x in ast.literal_eval(row["spoken_languages"])
        ]
        if not (
            minutes > 0
            and minutes.is_integer()
            and genres
            and countries
            and languages
            and row["overview"]
            and row["title"]
            and row["imdb_id"].startswith("tt")
        ):
            return None
        return {
            "id": row["imdb_id"],
            "title": row["title"],
            "year": year,
            "minutes": int(minutes),
            "genres": genres,
            "countries": countries,
            "languages": languages,
            "description": row["overview"],
            "source": SOURCE,
            "source_record": "https://www.themoviedb.org/movie/" + row["id"],
        }
    except (ValueError, SyntaxError, KeyError, TypeError):
        return None


def build():
    locale = Locale("ru")
    catalogue = {}
    with Path("movies_metadata.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            film = convert(row, locale)
            if film:
                catalogue.setdefault(film["id"], film)
    descriptions = json.loads(Path("descriptions_ru.json").read_text(encoding="utf-8"))
    if len(descriptions) != 45 or not descriptions.keys() <= catalogue.keys():
        raise ValueError(
            "Нужны 45 выбранных фильмов с полными метаданными и русскими описаниями"
        )
    small = [
        {**catalogue[film_id], "description": text}
        for film_id, text in descriptions.items()
    ]
    small += json.loads(Path("films_kz_example.json").read_text(encoding="utf-8"))
    # Common полностью входит в Epic с теми же id и описаниями.
    big = {film["id"]: film for film in small}
    for film in catalogue.values():
        if len(big) >= 1200:
            break
        big.setdefault(film["id"], film)
    if len(big) < 1000:
        raise ValueError("Недостаточно полных записей для Epic")
    save("films.json", small)
    save("films_big.json", list(big.values()))
    summary = {
        "source": SOURCE,
        "usable_source_films": len(catalogue),
        "small": len(small),
        "big": len(big),
        "small_missing_languages": sum(not film["languages"] for film in small),
        "big_missing_languages": sum(not film["languages"] for film in big.values()),
        "language_policy": "From spoken_languages; incomplete records excluded",
    }
    save("data_status.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
