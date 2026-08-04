"""HTTP routes for image-based and text-based wheat disease diagnosis."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from services.rag_pipeline import run_pipeline, run_pipeline_stream

router = APIRouter(prefix="/api", tags=["Diagnosis"])

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024


async def read_image_upload(image: UploadFile) -> bytes:
    """Validate and read an uploaded image into memory.

    The validation keeps unsupported content and oversized files from reaching
    the vision model, where failures are slower and harder to diagnose.
    """
    if image.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Image file is empty")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image file is too large")

    return image_bytes


@router.post("/diagnose")
async def diagnose(image: UploadFile = File(...)):
    """Diagnose wheat disease from an uploaded image."""
    image_bytes = await read_image_upload(image)

    result = await run_pipeline(image_bytes=image_bytes)

    return {"result": result}


@router.post("/diagnose/by_name_image")
async def diagnose_by_name_image(
    image: UploadFile = File(...),
    details: str = Form(...),
):
    """Diagnose wheat disease from an image plus user-provided details."""
    image_bytes = await read_image_upload(image)

    result = await run_pipeline(
        image_bytes=image_bytes,
        about_disease=details,
    )

    return {"result": result}


@router.post("/diagnose/by_name")
async def diagnose_by_name(
    details: str = Form(...),
):
    """Answer a wheat disease question using only the stored knowledge base."""
    result = await run_pipeline(
        image_bytes=None,
        about_disease=details,
    )

    return {"result": result}


@router.post("/diagnose/stream", response_class=StreamingResponse)
async def diagnose_stream(image: UploadFile = File(...)):
    """Stream a diagnosis response for an uploaded image."""
    image_bytes = await read_image_upload(image)
    return StreamingResponse(
        run_pipeline_stream(image_bytes=image_bytes),
        media_type="text/plain",
    )


@router.post("/diagnose/by_name_image/stream", response_class=StreamingResponse)
async def diagnose_by_name_image_stream(
    image: UploadFile = File(...),
    details: str = Form(...),
):
    """Stream a diagnosis response for an image plus user-provided details."""
    image_bytes = await read_image_upload(image)
    return StreamingResponse(
        run_pipeline_stream(image_bytes=image_bytes, about_disease=details),
        media_type="text/plain",
    )


@router.post("/diagnose/by_name/stream", response_class=StreamingResponse)
async def diagnose_by_name_stream(details: str = Form(...)):
    """Stream a text-only RAG response for a wheat disease question."""
    return StreamingResponse(
        run_pipeline_stream(image_bytes=None, about_disease=details),
        media_type="text/plain",
    )
