"""FastAPI application entry point for the wheat disease diagnosis service."""

from fastapi import FastAPI

from api.routes import router

app = FastAPI()

app.include_router(router)

# Local development command:
# uvicorn app.main:app --reload
