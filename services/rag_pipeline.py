"""High-level orchestration for image detection, retrieval, and generation."""

import asyncio
import sys
from pathlib import Path

from fastapi.concurrency import run_in_threadpool

BASE_DIR = Path(__file__).parent.parent
if str(BASE_DIR) not in sys.path:
    # Allows direct execution with `python services/rag_pipeline.py`.
    sys.path.insert(0, str(BASE_DIR))

from services.image_detection import diagnose_images
from services.run_query import get_query_engine, run_query, stream_query

BASE_DIR_PROCESSED = BASE_DIR / "data" / "processed"


async def run_pipeline(image_bytes: bytes | None, about_disease: str | None = None) -> str:
    """Run the diagnosis pipeline without blocking the FastAPI event loop."""
    return await run_in_threadpool(_run_pipeline_sync, image_bytes, about_disease)


def _run_pipeline_sync(image_bytes: bytes | None, about_disease: str | None = None) -> str:
    """Execute the synchronous RAG workflow used by the async API wrapper."""
    query_engine = get_query_engine(BASE_DIR_PROCESSED, "wheat_diseases", top_k=4)
    if image_bytes is not None:
        detected_disease = diagnose_images(image_bytes=image_bytes)
        response = run_query(query_engine, detected_disease, about_disease)
    else:
        response = run_query(query_engine, user_question=about_disease)

    return response


def run_pipeline_stream(image_bytes: bytes | None, about_disease: str | None = None):
    """Yield incremental response chunks for streaming API endpoints."""
    query_engine = get_query_engine(
        BASE_DIR_PROCESSED,
        "wheat_diseases",
        top_k=4,
        streaming=True,
    )
    detected_disease = diagnose_images(image_bytes=image_bytes) if image_bytes else None
    yield from stream_query(query_engine, detected_disease, about_disease)


if __name__ == "__main__":
    print(asyncio.run(run_pipeline(about_disease="rust", image_bytes=None)))

query_engine = get_query_engine(BASE_DIR_PROCESSED, "wheat_diseases", top_k=4)

response = query_engine.query("What is loose smut and how is it treated? Mention Corboxin if relevant.")
print(response.response)

for node in response.source_nodes:
    print(node.metadata, node.score)
    print(node.text[:200])
    print("---")