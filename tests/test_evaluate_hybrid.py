from types import SimpleNamespace

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from bot import chat_with_retrieval as retrieval
from bot.evaluate import EvaluationQuestion
from bot.evaluate_hybrid import evaluate_hybrid_questions


class _FakeEmbeddingModel:
    def encode(
        self,
        sentences: str | list[str],
        *,
        return_dense: bool = True,
        return_sparse: bool = True,
        return_colbert_vecs: bool = False,
    ) -> dict[str, object]:
        assert return_dense
        assert not return_colbert_vecs
        if isinstance(sentences, str):
            assert return_sparse
            return {
                "dense_vecs": SimpleNamespace(tolist=lambda: [0.1, 0.2]),
                "lexical_weights": {"27": 0.3, "4": 0.8},
            }

        assert not return_sparse
        return {
            "dense_vecs": [
                [1.0, 0.0] if sentence == "expected" else [0.0, 1.0]
                for sentence in sentences
            ],
            "lexical_weights": None,
        }


def test_retrieve_context_dense_sparse_fuses_named_vectors() -> None:
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        collection_name=retrieval.HYBRID_COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(size=2, distance=Distance.DOT),
        },
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )
    qdrant.upload_points(
        collection_name=retrieval.HYBRID_COLLECTION_NAME,
        points=[
            PointStruct(
                id=1,
                vector={
                    "dense": [0.1, 0.2],
                    "sparse": SparseVector(indices=[4, 27], values=[0.8, 0.3]),
                },
                payload={
                    "title": "Diego",
                    "section": "Opis",
                    "text": "Cień ze Starego Obozu.",
                },
            )
        ],
    )

    context = retrieval.retrieve_context_dense_sparse(
        "Kim jest Diego?",
        qdrant,
        _FakeEmbeddingModel(),  # type: ignore[arg-type]
        limit=1,
        candidate_limit=2,
    )

    assert context.endswith("Cień ze Starego Obozu.")
    qdrant.close()


def test_evaluate_hybrid_questions_runs_baseline_and_hybrid_rag() -> None:
    question = EvaluationQuestion(
        source={
            "question": "Kto to?",
            "expected_answer": "expected",
            "must_contain": ["Diego"],
        },
        question="Kto to?",
        expected_answer="expected",
        must_contain=["Diego"],
    )
    prompts: list[list[dict[str, str]]] = []

    def generate(messages: list[dict[str, str]]) -> str:
        prompts.append(messages)
        if messages[1]["content"] == question.question:
            return "Diego"
        return "Odpowiedź z kontekstem Diego"

    results = evaluate_hybrid_questions(
        [question],
        generate,
        lambda current_question, context: f"{current_question}: {context}",
        lambda current_question: "Fragment o Diego",
        _FakeEmbeddingModel(),
    )

    assert prompts[0][1]["content"] == "Kto to?"
    assert prompts[1][1]["content"] == "Kto to?: Fragment o Diego"
    assert results[0]["similarity_without_rag"] == 0.0
    assert results[0]["similarity_with_rag"] == 0.0
    assert results[0]["satisfactory_without_rag"] is True
    assert results[0]["satisfactory_with_rag"] is True
    assert results[0]["answer_with_rag"] == "Odpowiedź z kontekstem Diego"
