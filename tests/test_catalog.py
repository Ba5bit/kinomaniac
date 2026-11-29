import pytest
from babel import Locale

from catalog import convert


@pytest.fixture
def source_row():
    return {
        "id": "123",
        "imdb_id": "tt1234567",
        "title": "Source title",
        "release_date": "2001-05-06",
        "runtime": "95.0",
        "genres": "[{'name': 'Drama'}]",
        "production_countries": "[{'iso_3166_1': 'US'}]",
        "spoken_languages": "[{'iso_639_1': 'fr'}]",
        "overview": "Source description",
    }


def test_source_facts_are_preserved(source_row):
    film = convert(source_row, Locale("ru"))
    assert film["id"] == "tt1234567"
    assert (film["year"], film["minutes"]) == (2001, 95)
    assert film["languages"] == ["французский"]  # Не английский по стране США.
    assert film["description"] == "Source description"
    assert film["genres"] == ["драма"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("spoken_languages", "[]"),
        ("runtime", "0"),
        ("release_date", "not a date"),
        ("genres", "not a Python literal"),
    ],
)
def test_incomplete_source_rows_are_excluded(source_row, field, value):
    source_row[field] = value
    assert convert(source_row, Locale("ru")) is None
