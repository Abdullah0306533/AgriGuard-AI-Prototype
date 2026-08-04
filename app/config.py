"""Centralized LlamaIndex model configuration for retrieval and generation."""

from functools import lru_cache

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama


@lru_cache(maxsize=1)
def configure_llama_index() -> None:
    """Configure global LlamaIndex settings once per process.

    The embedding model and Ollama LLM are expensive to initialize, so this
    function is cached and called lazily by the query layer.
    """
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    Settings.llm = Ollama(
        model="mistral",
        request_timeout=300.0,
        context_window=4096,
    )
