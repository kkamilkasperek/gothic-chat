from pathlib import Path

import pytest

from bot.evaluate import (
    EvaluationQuestion,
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
        if messages[1]["content"] == question.question:
            return "Elvrich"
        return "Elvrich z retrievalem"

    results = evaluate_questions(
        [question],
        generate,
        lambda current_question, context: f"{current_question}: {context}",
        lambda current_question: "fragment źródłowy",
        FakeEmbeddingModel(),
    )

    assert prompts[0][1]["content"] == question.question
    assert prompts[1][1]["content"] == "Kto to?: fragment źródłowy"
    assert results[0]["similarity_without_rag"] == 0.0
    assert results[0]["similarity_with_rag"] == 0.0
    assert results[0]["satisfactory_without_rag"] is True
    assert results[0]["satisfactory_with_rag"] is True
    assert results[0]["answer_with_rag"] == "Elvrich z retrievalem"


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
