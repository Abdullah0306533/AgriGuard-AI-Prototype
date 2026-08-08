"""FastAPI application entry point for the wheat disease diagnosis service."""

from fastapi import FastAPI

from app.config import configure_llama_index
from api.routes import router
from services.run_query import get_query_engine
from services.rag_pipeline import BASE_DIR_PROCESSED

app = FastAPI()

app.include_router(router)


@app.on_event("startup")
async def warm_llama_index():
    configure_llama_index()
    get_query_engine(BASE_DIR_PROCESSED, "wheat_diseases", top_k=4)


# Local development command:
# uvicorn app.main:app --reload
