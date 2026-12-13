from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector

from scripts.embed_and_store_hybrid import (
    COLLECTION_NAME,
    DENSE_VECTOR_NAME,
    EMBEDDING_DIM,
    SPARSE_VECTOR_NAME,
    build_point,
    recreate_collection,
)


def test_build_point_stores_dense_sparse_and_payload() -> None:
    metadata = {"title": "Gomez", "section": "Historia"}
    point = build_point(
        point_id=1,
        text="Treść artykułu",
        metadata=metadata,
        dense_embedding=[0.25] * EMBEDDING_DIM,
        sparse_embedding={"27": 0.3, "4": 0.8},
    )

    assert point.id == 1
    assert point.vector[DENSE_VECTOR_NAME] == [0.25] * EMBEDDING_DIM
    sparse_vector = point.vector[SPARSE_VECTOR_NAME]
    assert isinstance(sparse_vector, SparseVector)
    assert sparse_vector.indices == [4, 27]
    assert sparse_vector.values == [0.8, 0.3]
    assert point.payload == {
        "title": "Gomez",
        "section": "Historia",
        "text": "Treść artykułu",
    }
    assert metadata == {"title": "Gomez", "section": "Historia"}


def test_recreate_collection_creates_named_dense_and_sparse_vectors() -> None:
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(COLLECTION_NAME, vectors_config={})

    recreate_collection(qdrant)

    collection = qdrant.get_collection(COLLECTION_NAME)
    assert set(collection.config.params.vectors) == {DENSE_VECTOR_NAME}
    assert collection.config.params.vectors[DENSE_VECTOR_NAME].size == EMBEDDING_DIM
    assert set(collection.config.params.sparse_vectors) == {SPARSE_VECTOR_NAME}