"""High-level orchestration for image detection, retrieval, and generation."""

import asyncio
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
if str(BASE_DIR) not in sys.path:
    # Allows direct execution with `python services/rag_pipeline.py`.
    sys.path.insert(0, str(BASE_DIR))

from services.image_detection import diagnose_images
from services.run_query import (
    get_query_engine,
    run_query,
    run_query_async,
    stream_query,
    stream_query_async,
)

BASE_DIR_PROCESSED = BASE_DIR / "data" / "processed"


async def run_pipeline(image_bytes: bytes | None, about_disease: str | None = None,) -> str:
    """Run the diagnosis pipeline without blocking the FastAPI event loop."""
    return await _run_pipeline_async(image_bytes, about_disease)


def _run_pipeline_sync(image_bytes: bytes | None, about_disease: str | None = None) -> str:
    """Execute the synchronous RAG workflow used by the async API wrapper."""
    query_engine = get_query_engine(BASE_DIR_PROCESSED, "wheat_diseases", top_k=4)
    if image_bytes is not None:
        detected_disease = diagnose_images(image_bytes=image_bytes,)
        response = run_query(query_engine, detected_disease, about_disease)
    else:
        response = run_query(query_engine, user_question=about_disease)

    return response


async def _run_pipeline_async(
        image_bytes: bytes | None,
        about_disease: str | None = None,
) -> str:
    query_engine = await asyncio.to_thread(
        get_query_engine,
        BASE_DIR_PROCESSED,
        "wheat_diseases",
        4,
        False,
    )
    if image_bytes is not None:
        detected_disease = await asyncio.to_thread(
            diagnose_images,
            image_bytes,
        )
        response = await run_query_async(
            query_engine,
            detected_disease,
            about_disease,
        )
    else:
        response = await run_query_async(query_engine, user_question=about_disease)

    return response


async def run_pipeline_stream(image_bytes: bytes | None, about_disease: str | None = None):
    """Yield incremental response chunks for streaming API endpoints."""
    query_engine = await asyncio.to_thread(
        get_query_engine,
        BASE_DIR_PROCESSED,
        "wheat_diseases",
        4,
        True,
    )
    detected_disease = (
        await asyncio.to_thread(diagnose_images, image_bytes) if image_bytes else None
    )
    async for chunk in stream_query_async(query_engine, detected_disease, about_disease):
        yield chunk


if __name__ == "__main__":
    print(asyncio.run(run_pipeline(about_disease="rust", image_bytes=None)))

# for retrieval testing
# query_engine = get_query_engine(BASE_DIR_PROCESSED, "wheat_diseases", top_k=4)
#
# response = query_engine.query("What is loose smut and how is it treated? Mention Corboxin if relevant.")
# print(response.response)
#
# for node in response.source_nodes:
#     print(node.metadata, node.score)
#     print(node.text[:200])
#     print("---")
#
# with open(r"C:\Users\Pc\Desktop\loose-smut-300-1_1.png", "rb") as f:
#     image_bytes = f.read()
# result=run_pipeline(image_bytes=image_bytes)
# print(result)
