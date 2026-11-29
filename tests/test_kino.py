import json
from types import SimpleNamespace

try:
    import httpx2 as httpx
except ImportError:
    import httpx
import openai
import pytest

import kino


class Fake:
    def __init__(self, answer=None, filters=None, error=None, refusal=False):
        self.answer = answer or {
            "status": "ok",
            "reason": "",
            "picks": [{"film_id": "a", "why": "Подходит"}],
        }
        self.filters = filters or {}
        self.error, self.refusal = error, refusal
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        schema = kwargs["response_format"]
        if schema is kino.Filters:
            parsed = schema.model_validate(self.filters)
        else:
            if self.error:
                raise self.error
            parsed = None if self.refusal else schema.model_validate(self.answer)
        message = SimpleNamespace(
            parsed=parsed,
            refusal="refused" if self.refusal and schema is kino.Choice else None,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )


@pytest.fixture
def films():
    return [
        {
            "id": "a",
            "title": "Источник A",
            "year": 2000,
            "minutes": 80,
            "description": "Описание A",
            "genres": ["драма"],
            "countries": ["Казахстан"],
            "languages": ["казахский"],
        },
        {
            "id": "b",
            "title": "Источник B",
            "year": 2020,
            "minutes": 150,
            "description": "Описание B",
            "genres": ["комедия"],
            "countries": ["США"],
            "languages": ["английский"],
        },
    ]


@pytest.fixture(autouse=True)
def isolated_log(monkeypatch, tmp_path):
    monkeypatch.setenv("KINO_LOG", str(tmp_path / "calls.jsonl"))
    monkeypatch.delenv("OPENAI_REASONING_EFFORT", raising=False)
    return tmp_path / "calls.jsonl"


def answer(*ids, status="ok"):
    return {
        "status": status,
        "reason": "",
        "picks": [{"film_id": row_index, "why": "Подходит"} for row_index in ids],
    }


def test_unknown_id_is_atomic(films, capsys, isolated_log):
    assert kino.pick(Fake(answer("a", "alien")), "test", "фильм", films) == (
        "invalid",
        [],
    )
    assert "Источник A" not in capsys.readouterr().out
    row = json.loads(isolated_log.read_text(encoding="utf-8").splitlines()[-1])
    assert row["rejected"] == ["alien"]


@pytest.mark.parametrize(
    "payload",
    [
        answer("a", "a"),
        answer("a", "b", "a", "b"),
        answer(),
        answer("a", status="no_match"),
    ],
)
def test_invalid_semantics(films, payload):
    assert kino.pick(Fake(payload), "test", "фильм", films) == ("invalid", [])


def test_no_match(films):
    assert kino.pick(Fake(answer(status="no_match")), "test", "фильм", films) == (
        "no_match",
        [],
    )


def test_catalogue_printed_and_passed(films, capsys):
    client = Fake()
    assert kino.pick(client, "test", "мой запрос", films) == ("ok", ["a"])
    output = capsys.readouterr().out
    assert all(x in output for x in ["Источник A", "2000", "80", "Описание A"])
    prompt = client.calls[-1]["messages"][-1]["content"]
    assert "<запрос>мой запрос</запрос>" in prompt
    assert json.dumps(films, ensure_ascii=False) in prompt


def test_filters_remove_from_prompt_and_output(films):
    client = Fake(answer("a", "b"), filters={"max_minutes": 90})
    assert kino.pick(client, "test", "до 90 минут", films) == ("invalid", [])
    assert "Источник B" not in client.calls[-1]["messages"][-1]["content"]


@pytest.mark.parametrize(
    "filters,expected",
    [
        ({"year_from": 2001}, False),
        ({"year_to": 2000}, True),
        ({"languages": ["английский"]}, False),
        ({"languages": ["казахский"]}, True),
        ({"exclude_genres": ["драма"]}, False),
        ({"must_genres": ["комедия"]}, False),
        ({"max_minutes": 80}, True),
    ],
)
def test_hard_filters(films, filters, expected):
    assert kino.matches(films[0], kino.Filters(**filters)) is expected


def test_unknown_language_is_not_inferred(films):
    films[0]["languages"] = []
    assert not kino.matches(films[0], kino.Filters(languages=["казахский"]))


@pytest.mark.parametrize("language", ["қазақ", "қазақша", "қазақ тілі", "Kazakh"])
def test_kazakh_language_alias_keeps_matching_film(films, language):
    client = Fake(filters={"languages": [language]})
    assert kino.pick(client, "test", "query", films) == ("ok", ["a"])


def test_unknown_filter_language_is_preserved(films):
    client = Fake(filters={"languages": ["несуществующий"]})
    filters, outcome = kino.extract_filters(client, "test", "query", films)
    assert outcome == "ok"
    assert filters.languages == ["несуществующий"]
    assert not any(kino.matches(film, filters) for film in films)


def test_refusal(films):
    assert kino.pick(Fake(refusal=True), "test", "фильм", films) == ("refusal", [])


def test_schema_error(films):
    assert kino.pick(Fake({"status": "wrong"}), "test", "фильм", films) == (
        "invalid",
        [],
    )


def test_connection(films):
    error = openai.APIConnectionError(request=httpx.Request("POST", "http://localhost"))
    assert kino.pick(Fake(error=error), "test", "фильм", films) == ("no_connection", [])


@pytest.mark.parametrize("status", [401, 429, 500, 503])
def test_status(films, status):
    error = openai.APIStatusError(
        "secret must not leak",
        response=httpx.Response(
            status, request=httpx.Request("POST", "http://localhost")
        ),
        body=None,
    )
    assert kino.pick(Fake(error=error), "test", "фильм", films) == (
        f"error_{status}",
        [],
    )


def test_foreign_catalogue_and_integer_ids(films):
    films[0]["id"] = 777
    assert kino.pick(Fake(answer(777)), "test", "фильм", films[:1]) == ("ok", [777])
    assert kino.pick(Fake(answer("a")), "test", "фильм", films[:1]) == ("invalid", [])


def test_big_only_shortlist(films, monkeypatch):
    monkeypatch.setattr(kino, "candidates", lambda query, film, k, filters: ["a"])
    client = Fake(answer("b"))
    assert kino.pick_big(client, "test", "фильм", films) == ("invalid", [])
    assert "Источник B" not in client.calls[-1]["messages"][-1]["content"]


def test_evaluation_requires_quality(films):
    from check import evaluate

    assert not evaluate("ok", ["b"], {"must": ["a"]}, films)[0]
    assert not evaluate("ok", ["a"], {"forbid": ["a"]}, films)[0]
    assert evaluate("no_match", [], {"no_match": True}, films)[0]
    assert not evaluate("no_connection", [], {"no_match": True}, films)[0]
    assert not evaluate("ok", ["b"], {"filters": {"max_minutes": 90}}, films)[0]


@pytest.mark.parametrize("outcome", ["error_404", "error_401", "error_429", "no_connection"])
def test_suite_stops_after_api_error(films, monkeypatch, outcome):
    import check

    calls = []

    def failed_pick(client, model, query, catalogue):
        calls.append(query)
        return outcome, []

    monkeypatch.setattr(check, "pick", failed_pick)
    queries = [{"query": "test", "expect": {}}] * 33
    results = check.run_suite(None, "test", films, queries, "small", 3)
    assert len(calls) == 1
    assert len(results) == 1
    assert results[0]["outcome"] == outcome


def test_retrieval_cosine_filters_and_bound(films, monkeypatch):
    import numpy as np

    import retrieval

    monkeypatch.setattr(
        retrieval, "vectors", lambda catalogue_films: np.array([[1.0, 0.0], [0.0, 1.0]])
    )
    monkeypatch.setattr(retrieval, "encode", lambda texts: np.array([[0.0, 1.0]]))
    assert retrieval.retrieve("фильм", films, 1) == ["b"]
    assert retrieval.retrieve("фильм", films, 0) == []


def test_candidates_uses_same_filters(films, monkeypatch):
    import retrieval

    monkeypatch.setattr(
        retrieval,
        "retrieve",
        lambda query, catalogue_films, k: [film["id"] for film in catalogue_films][:k],
    )
    assert kino.candidates(
        "до 90 минут", films, filters=kino.Filters(max_minutes=90)
    ) == ["a"]
    assert (
        kino.candidates("до 10 минут", films, filters=kino.Filters(max_minutes=10))
        == []
    )


def test_index_reuses_subsets_and_rejects_stale_data(films, monkeypatch, tmp_path):
    import numpy as np

    import retrieval

    monkeypatch.setattr(retrieval, "INDEX", tmp_path / "index.npz")
    monkeypatch.setattr(
        retrieval, "encode", lambda texts: np.array([[1.0, 0.0], [0.0, 1.0]])
    )
    retrieval.build_index(films)
    np.testing.assert_equal(retrieval.vectors([films[1]]), [[0.0, 1.0]])
    films[1]["description"] = "Новое описание"
    with pytest.raises(RuntimeError, match="Каталог изменился"):
        retrieval.vectors([films[1]])


def test_encoder_ignores_padding(monkeypatch):
    import numpy as np
    import torch

    import retrieval

    # Большой вектор padding не должен влиять на результат первого текста.
    hidden = torch.tensor([[[2.0, 0.0], [999.0, 999.0]], [[0.0, 2.0], [0.0, 4.0]]])

    def tokenizer(texts, **kwargs):
        return {"attention_mask": torch.tensor([[1, 0], [1, 1]])}

    def model(**kwargs):
        return SimpleNamespace(last_hidden_state=hidden)

    monkeypatch.setattr(retrieval, "encoder", lambda: (tokenizer, model))
    np.testing.assert_allclose(
        retrieval.encode(["короткий", "длинный текст"]), [[1.0, 0.0], [0.0, 1.0]]
    )
