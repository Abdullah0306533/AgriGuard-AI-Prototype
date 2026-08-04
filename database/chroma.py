"""ChromaDB persistence helpers for processed document embeddings."""

from pathlib import Path
from typing import Sequence

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex, Document
from llama_index.vector_stores.chroma import ChromaVectorStore


def store_processed_data(
    path: Path,
    documents: Sequence[Document],
    collection_name: str,
):
    """Store documents in a persistent Chroma collection and return a query engine."""
    chroma_collection = chromadb.PersistentClient(path=str(path)).get_or_create_collection(
        name=collection_name
    )

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents=documents,
        storage_context=storage_context,
    )

    return index.as_query_engine()
