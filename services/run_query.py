"""Query engine construction, prompt creation, and LLM response helpers."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from functools import lru_cache
from pathlib import Path

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.config import configure_llama_index


@lru_cache(maxsize=4)
def get_query_engine(
        path: Path,
        collection_name: str,
        top_k: int = 5,
        streaming: bool = False,
) -> BaseQueryEngine:
    """Create or reuse a Chroma-backed LlamaIndex query engine."""

    configure_llama_index()

    collection = (
        chromadb.PersistentClient(path=str(path))
        .get_or_create_collection(collection_name)
    )

    vector_store = ChromaVectorStore(collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    return index.as_query_engine(
        similarity_top_k=top_k,
        streaming=streaming,
    )


def build_retrieval_query(
        image_detection: str | None = None,
        user_question: str | None = None,
) -> str:
    """Build the semantic search query."""

    query_parts = []

    if image_detection:
        query_parts.append(image_detection)

    if user_question:
        query_parts.append(user_question)

    if not query_parts:
        return "Common wheat diseases"

    return "\n".join(query_parts)


def build_prompt(
        context: str,
        image_detection: str | None = None,
        user_question: str | None = None,
) -> str:
    """Build the final prompt sent to the LLM."""

    prompt = f"""
You are an expert agricultural advisor specializing in wheat diseases.

Detected disease:
{image_detection}

Retrieved Knowledge:
{context}
"""

    if user_question:
        prompt += f"""

The farmer's question:

{user_question}

Answer the question using ONLY the retrieved knowledge above.
"""

    else:
        prompt += """

Using ONLY the retrieved knowledge above, provide:

- Disease name
- Cause
- Symptoms
- Severity
- Treatment
- Recommended fungicides (active ingredients if available)
- Preventive measures
- Additional advice for farmers
"""

    prompt += """

Rules:

- Use ONLY the retrieved knowledge.
- Do not hallucinate.
- If the retrieved knowledge is insufficient, clearly say so.
- If the detected disease does not match the retrieved information, mention the uncertainty.
- Give concise, practical recommendations.
"""

    return prompt


def retrieve_context(
        query_engine: BaseQueryEngine,
        image_detection: str | None = None,
        user_question: str | None = None,
) -> str:
    """Retrieve relevant document chunks."""

    retrieval_query = build_retrieval_query(
        image_detection=image_detection,
        user_question=user_question,
    )

    nodes = query_engine.retriever.retrieve(retrieval_query)

    # Debug retrieval
    print(f"\nRetrieval Query: {retrieval_query}\n")

    for i, node in enumerate(nodes, start=1):
        print(f"Node {i}")
        print("Score:", node.score)
        print(node.metadata)
        print(node.text[:300])
        print("-" * 80)

    return "\n\n".join(node.text for node in nodes)


def run_query(
        query_engine: BaseQueryEngine,
        image_detection: str | None = None,
        user_question: str | None = None,
) -> str:
    context = retrieve_context(
        query_engine,
        image_detection=image_detection,
        user_question=user_question,
    )

    prompt = build_prompt(
        context=context,
        image_detection=image_detection,
        user_question=user_question,
    )

    response = Settings.llm.complete(prompt)
    return response.text


async def run_query_async(
        query_engine: BaseQueryEngine,
        image_detection: str | None = None,
        user_question: str | None = None,
) -> str:
    context = await asyncio.to_thread(
        retrieve_context,
        query_engine,
        image_detection,
        user_question,
    )

    prompt = build_prompt(
        context=context,
        image_detection=image_detection,
        user_question=user_question,
    )

    llm = Settings.llm
    if hasattr(llm, "acomplete"):
        response = await llm.acomplete(prompt)
    else:
        response = await asyncio.to_thread(llm.complete, prompt)

    return response.text


def stream_query(
        query_engine: BaseQueryEngine,
        image_detection: str | None = None,
        user_question: str | None = None,
) -> Iterator[str]:
    context = retrieve_context(
        query_engine,
        image_detection=image_detection,
        user_question=user_question,
    )

    prompt = build_prompt(
        context=context,
        image_detection=image_detection,
        user_question=user_question,
    )

    response_stream = Settings.llm.stream_complete(prompt)

    for chunk in response_stream:
        yield chunk.delta


async def stream_query_async(
        query_engine: BaseQueryEngine,
        image_detection: str | None = None,
        user_question: str | None = None,
) -> AsyncIterator[str]:
    context = await asyncio.to_thread(
        retrieve_context,
        query_engine,
        image_detection,
        user_question,
    )

    prompt = build_prompt(
        context=context,
        image_detection=image_detection,
        user_question=user_question,
    )

    llm = Settings.llm
    if hasattr(llm, "astream_complete"):
        response_stream = await llm.astream_complete(prompt)
        async for chunk in response_stream:
            yield chunk.delta
    else:
        response_stream = await asyncio.to_thread(llm.stream_complete, prompt)
        for chunk in response_stream:
            yield chunk.delta
