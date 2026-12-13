import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from chunker import process_article
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from tqdm import tqdm

MODEL_NAME = "BAAI/bge-m3"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "gothicpedia_hybrid"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
EMBEDDING_DIM = 1024
BATCH_SIZE = 64
UPLOAD_BATCH_SIZE = 500
INPUT_DIR = Path("data/parsed_json")


def build_point(
    point_id: int,
    text: str,
    metadata: Mapping[str, Any],
    dense_embedding: Sequence[float],
    sparse_embedding: Mapping[str, float],
) -> PointStruct:
    payload = dict(metadata)
    payload["text"] = text

    sparse_items = sorted(
        (int(token_id), float(weight))
        for token_id, weight in sparse_embedding.items()
    )

    return PointStruct(
        id=point_id,
        vector={
            DENSE_VECTOR_NAME: [float(value) for value in dense_embedding],
            SPARSE_VECTOR_NAME: SparseVector(
                indices=[token_id for token_id, _ in sparse_items],
                values=[weight for _, weight in sparse_items],
            ),
        },
        payload=payload,
    )


def recreate_collection(qdrant: QdrantClient) -> None:
    if qdrant.collection_exists(collection_name=COLLECTION_NAME):
        qdrant.delete_collection(collection_name=COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}'.")

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.DOT,
            )
        },
        sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams()},
    )


def main() -> None:
    print(f"Connecting to Qdrant at {QDRANT_URL}...")
    qdrant = QdrantClient(url=QDRANT_URL)

    print(f"Creating Qdrant collection '{COLLECTION_NAME}'...")
    recreate_collection(qdrant)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Loading embedding model: {MODEL_NAME}")
    print(f"Using device: {device}")

    model = BGEM3FlagModel(
        MODEL_NAME,
        devices=device,
        use_fp16=device == "cuda",
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    json_files = list(INPUT_DIR.glob("*.json"))
    print(f"Found {len(json_files)} files to process in {INPUT_DIR}.")

    points_buffer: list[PointStruct] = []
    current_id = 1
    total_uploaded = 0

    for file_path in tqdm(json_files, desc="Processing articles"):
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        chunks = process_article(data)
        if not chunks:
            continue

        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        embeddings: dict[str, Any] = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            max_length=1024,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_embeddings = embeddings["dense_vecs"]
        sparse_embeddings = embeddings["lexical_weights"]
        if dense_embeddings is None or sparse_embeddings is None:
            raise RuntimeError("BGE-M3 did not return both dense and sparse vectors.")

        for text, metadata, dense_embedding, sparse_embedding in zip(
            texts,
            metadatas,
            dense_embeddings,
            sparse_embeddings,
            strict=True,
        ):
            points_buffer.append(
                build_point(
                    point_id=current_id,
                    text=text,
                    metadata=metadata,
                    dense_embedding=dense_embedding,
                    sparse_embedding=sparse_embedding,
                )
            )
            current_id += 1

        if len(points_buffer) >= UPLOAD_BATCH_SIZE:
            qdrant.upload_points(
                collection_name=COLLECTION_NAME,
                points=points_buffer,
                batch_size=BATCH_SIZE,
            )
            total_uploaded += len(points_buffer)
            points_buffer = []

    if points_buffer:
        qdrant.upload_points(
            collection_name=COLLECTION_NAME,
            points=points_buffer,
            batch_size=BATCH_SIZE,
        )
        total_uploaded += len(points_buffer)

    print(
        "Embedding and Qdrant upload complete! "
        f"Total uploaded: {total_uploaded} chunks."
    )


if __name__ == "__main__":
    main()
