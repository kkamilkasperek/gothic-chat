from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

from bot import chat_with_retrieval as retrieval
from bot import chat_with_retrieval_gemini as gemini
from bot.evaluate import (
    EvaluationQuestion,
    RateLimiter,
    cosine_similarities,
    evaluate_questions,
    load_questions,
    matches_must_contain,
)


class FakeEmbeddingModel:
    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = False,
    ) -> list[list[float]]:
        assert normalize_embeddings
        return [
            [1.0, 0.0] if sentence == "expected" else [0.0, 1.0]
            for sentence in sentences
        ]


@pytest.mark.parametrize(
    ("answer", "requirements", "expected"),
    [
        ("To jest odpowiedź: BARTOK!", ["Bartok"], True),
        ("Mowa o Elvrichu.", ["Elvrich"], True),
        ("To była śmiertelna fala.", ["Śmiertelna"], True),
        ("Spotykamy ją w BenSali", ["Ben", "Sala|Sali"], True),
        ("Znam tylko jedną nazwę: Parvez", ["Parvez", "Taran"], False),
        ("Nazwa nie występuje", ["Qq|Zz"], False),
        ("Dowolna odpowiedź", [], True),
    ],
)
def test_matches_must_contain(
    answer: str,
    requirements: list[str],
    expected: bool,
) -> None:
    assert matches_must_contain(answer, requirements) is expected


def test_cosine_similarities_uses_normalized_embeddings() -> None:
    scores = cosine_similarities(
        ["answer", "expected"],
        "expected",
        FakeEmbeddingModel(),
    )

    assert scores == [0.0, 1.0]


def test_evaluate_questions_runs_baseline_then_retrieval() -> None:
    question = EvaluationQuestion(
        source={
            "question": "Kto to?",
            "expected_answer": "expected",
            "must_contain": ["Elvrich"],
        },
        question="Kto to?",
        expected_answer="expected",
        must_contain=["Elvrich"],
    )
    prompts: list[list[dict[str, str]]] = []

    def generate(messages: list[dict[str, str]]) -> str:
        prompts.append(messages)
        content = messages[1]["content"]
        if content == question.question:
            return "Elvrich"
        if "fragment z rerankerem" in content:
            return "Elvrich z rerankerem"
        return "Elvrich z retrievalem"

    results = evaluate_questions(
        [question],
        generate,
        lambda current_question, context: f"{current_question}: {context}",
        lambda current_question: "fragment źródłowy",
        lambda current_question: "fragment z rerankerem",
        FakeEmbeddingModel(),
    )

    assert prompts[0][1]["content"] == question.question
    assert prompts[1][1]["content"] == "Kto to?: fragment źródłowy"
    assert prompts[2][1]["content"] == "Kto to?: fragment z rerankerem"
    assert results[0]["similarity_without_rag"] == 0.0
    assert results[0]["similarity_with_rag"] == 0.0
    assert results[0]["similarity_with_rag_reranker"] == 0.0
    assert results[0]["satisfactory_without_rag"] is True
    assert results[0]["satisfactory_with_rag"] is True
    assert results[0]["satisfactory_with_rag_reranker"] is True
    assert results[0]["answer_with_rag"] == "Elvrich z retrievalem"
    assert results[0]["answer_with_rag_reranker"] == "Elvrich z rerankerem"


class _FakeVector:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return self._values


class _FakeQueryEncoder:
    def encode(self, query: str, normalize_embeddings: bool = False) -> _FakeVector:
        assert normalize_embeddings
        assert query == "Kim jest Diego?"
        return _FakeVector([0.1, 0.2])


class _FakeQdrant:
    def __init__(self, points: list[SimpleNamespace]) -> None:
        self._points = points
        self.calls: list[dict[str, object]] = []

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        limit: int,
    ) -> SimpleNamespace:
        self.calls.append(
            {
                "collection_name": collection_name,
                "query": query,
                "limit": limit,
            }
        )
        return SimpleNamespace(points=self._points)


class _FakeReranker:
    def __init__(self, ranks: list[dict[str, float | int]]) -> None:
        self._ranks = ranks
        self.calls: list[dict[str, object]] = []

    def rank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 8,
    ) -> list[dict[str, float | int]]:
        self.calls.append({"query": query, "documents": documents, "top_k": top_k})
        return self._ranks


def test_retrieve_context_with_reranker_ranks_candidates_and_skips_empty() -> None:
    qdrant = _FakeQdrant(
        [
            SimpleNamespace(
                payload={"title": "Pusty", "section": "Brak", "text": "   "},
                score=0.9,
            ),
            SimpleNamespace(
                payload={"title": "Corristo", "section": "Opis", "text": "Mag Ognia."},
                score=0.8,
            ),
            SimpleNamespace(
                payload={"title": "Diego", "section": "Opis", "text": "Cień ze Starego Obozu."},
                score=0.7,
            ),
        ]
    )
    reranker = _FakeReranker(
        [
            {"corpus_id": 1, "score": 0.9512},
            {"corpus_id": 0, "score": 0.4321},
        ]
    )

    context = retrieval.retrieve_context_with_reranker(
        "Kim jest Diego?",
        qdrant,  # type: ignore[arg-type]
        _FakeQueryEncoder(),  # type: ignore[arg-type]
        reranker,  # type: ignore[arg-type]
        candidate_limit=25,
        top_k=2,
    )

    assert qdrant.calls == [
        {
            "collection_name": retrieval.COLLECTION_NAME,
            "query": [0.1, 0.2],
            "limit": 25,
        }
    ]
    assert reranker.calls == [
        {
            "query": "Kim jest Diego?",
            "documents": ["Mag Ognia.", "Cień ze Starego Obozu."],
            "top_k": 2,
        }
    ]
    assert context == (
        "[1] Diego — Opis (trafność: 0.9512)\nCień ze Starego Obozu.\n\n"
        "[2] Corristo — Opis (trafność: 0.4321)\nMag Ognia."
    )


def test_retrieve_context_with_reranker_returns_empty_when_no_candidates() -> None:
    qdrant = _FakeQdrant([])
    reranker = _FakeReranker([])

    context = retrieval.retrieve_context_with_reranker(
        "Kim jest Diego?",
        qdrant,  # type: ignore[arg-type]
        _FakeQueryEncoder(),  # type: ignore[arg-type]
        reranker,  # type: ignore[arg-type]
    )

    assert context == ""
    assert reranker.calls == []


def test_load_questions_skips_empty_question_records(tmp_path: Path) -> None:
    input_path = tmp_path / "questions.jsonl"
    input_path.write_text(
        '{"question":"","expected_answer":"","must_contain":[]}\n'
        '{"question":"Pytanie?","expected_answer":"Odpowiedź","must_contain":["test"]}\n',
        encoding="utf-8",
    )

    questions = load_questions(input_path)

    assert len(questions) == 1
    assert questions[0].question == "Pytanie?"


def test_load_questions_reports_invalid_json_line(tmp_path: Path) -> None:
    input_path = tmp_path / "questions.jsonl"
    input_path.write_text(
        '{"question":"ok","expected_answer":"ok","must_contain":[]}\n'
        "not-json\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"questions\.jsonl:2: invalid JSON"):
        load_questions(input_path)


def _make_rate_limit_error(
    *,
    quota_id: str = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
    description: str = "Generate content requests per minute limit exceeded on Free Tier.",
    retry_delay: str = "3s",
    message_retry: str = "Please retry in 3.064716873s.",
) -> errors.ClientError:
    payload = {
        "error": {
            "code": 429,
            "message": f"You exceeded your current quota. {message_retry}",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "description": description,
                            "quotaId": quota_id,
                        }
                    ],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": retry_delay,
                },
            ],
        }
    }
    return errors.ClientError(429, payload)


def test_rate_limiter_enforces_minimum_interval() -> None:
    now = 100.0
    sleeps: list[float] = []

    def clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = RateLimiter(min_interval_seconds=4.0, clock=clock, sleep=fake_sleep)

    limiter.wait()
    assert sleeps == []

    now += 1.5
    limiter.wait()
    assert sleeps == [pytest.approx(2.5)]

    now += 5.0
    limiter.wait()
    assert sleeps == [pytest.approx(2.5)]


def test_rate_limiter_noop_when_disabled() -> None:
    sleeps: list[float] = []
    limiter = RateLimiter(
        min_interval_seconds=0.0,
        clock=lambda: 0.0,
        sleep=sleeps.append,
    )

    limiter.wait()
    limiter.wait()
    assert sleeps == []


def test_extract_retry_delay_seconds_prefers_higher_parsed_delay() -> None:
    error = _make_rate_limit_error(
        retry_delay="3s",
        message_retry="Please retry in 3.064716873s.",
    )
    assert gemini.extract_retry_delay_seconds(error) == pytest.approx(3.064716873)


def test_is_daily_quota_error_distinguishes_rpm_from_rpd() -> None:
    rpm_error = _make_rate_limit_error(
        quota_id="GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
        description="Generate content requests per minute limit exceeded on Free Tier.",
    )
    rpd_error = _make_rate_limit_error(
        quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        description="Generate content requests per day limit exceeded on Free Tier.",
    )

    assert gemini.is_daily_quota_error(rpm_error) is False
    assert gemini.is_daily_quota_error(rpd_error) is True


def test_generate_answer_retries_on_429_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []
    notifications: list[tuple[float, int, int]] = []
    rpm_error = _make_rate_limit_error()

    class FakeModels:
        def generate_content(self, **_: object) -> SimpleNamespace:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise rpm_error
            return SimpleNamespace(text="Odpowiedź")

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini.time, "sleep", sleeps.append)

    result = gemini.generate_answer(
        [{"role": "user", "content": "Kim jest Diego?"}],
        max_rate_limit_retries=3,
        on_rate_limit_wait=lambda delay, attempt, limit: notifications.append(
            (delay, attempt, limit)
        ),
    )

    assert result == "Odpowiedź"
    assert attempts == 2
    assert sleeps == [pytest.approx(3.064716873 + gemini.RATE_LIMIT_BUFFER_SECONDS)]
    assert notifications == [
        (pytest.approx(3.064716873 + gemini.RATE_LIMIT_BUFFER_SECONDS), 1, 3)
    ]


def test_generate_answer_does_not_retry_daily_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    rpd_error = _make_rate_limit_error(
        quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        description="Generate content requests per day limit exceeded on Free Tier.",
    )

    class FakeModels:
        def generate_content(self, **_: object) -> SimpleNamespace:
            raise rpd_error

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini.time, "sleep", sleeps.append)

    with pytest.raises(errors.ClientError):
        gemini.generate_answer([{"role": "user", "content": "Kim jest Diego?"}])

    assert sleeps == []


def test_generate_answer_does_not_retry_non_429_client_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    bad_request = errors.ClientError(
        400,
        {"error": {"code": 400, "message": "Invalid argument", "status": "INVALID_ARGUMENT"}},
    )

    class FakeModels:
        def generate_content(self, **_: object) -> SimpleNamespace:
            raise bad_request

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini.time, "sleep", sleeps.append)

    with pytest.raises(errors.ClientError):
        gemini.generate_answer([{"role": "user", "content": "Kim jest Diego?"}])

    assert sleeps == []


def test_generate_answer_raises_after_max_rate_limit_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []
    rpm_error = _make_rate_limit_error()

    class FakeModels:
        def generate_content(self, **_: object) -> SimpleNamespace:
            nonlocal attempts
            attempts += 1
            raise rpm_error

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini.time, "sleep", sleeps.append)

    with pytest.raises(errors.ClientError):
        gemini.generate_answer(
            [{"role": "user", "content": "Kim jest Diego?"}],
            max_rate_limit_retries=2,
        )

    assert attempts == 3
    assert len(sleeps) == 2
