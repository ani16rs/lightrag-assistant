"""
Backend module providing GraphFoundationModel - a wrapper around LightRAG.
"""

import os

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc

# Default model configuration
LLM_MODEL = "gpt-5-nano"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
EMBEDDING_MAX_TOKEN_SIZE = 8192
WORKING_DIR = "./rag_storage"


def _require_openai_api_key() -> str:
    """Return OPENAI_API_KEY or raise a clear configuration error."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Set it in your shell environment before running."
        )
    return api_key


async def gpt_5_nano_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    **kwargs,
    ) -> str:
    """Complete a prompt using gpt-5-nano via OpenAI-compatible API."""
    if history_messages is None:
        history_messages = []
    return await openai_complete_if_cache(
        "gpt-5-nano",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=_require_openai_api_key(),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        **kwargs,
    )


async def _llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    **kwargs,
    ) -> str:
    """LLM model function using gpt-5-nano."""
    return await gpt_5_nano_complete(
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


def _create_embedding_func() -> EmbeddingFunc:
    """Create embedding function using OpenAI defaults."""
    async def _embed(texts: list[str]):
        return await openai_embed(texts, model=EMBEDDING_MODEL)

    return EmbeddingFunc(
        embedding_dim=EMBEDDING_DIM,
        max_token_size=EMBEDDING_MAX_TOKEN_SIZE,
        func=_embed,
    )


class GraphFoundationModel:
    """
    Wrapper class that interfaces with the LightRAG library.
    Provides insert and query methods with persistence via ./rag_storage.
    """

    def __init__(self, working_dir: str = WORKING_DIR):
        """
        Initialize the GraphFoundationModel with LightRAG.

        If ./rag_storage (or the given working_dir) already exists,
        LightRAG will reload from the existing storage.
        """
        self._working_dir = working_dir
        self._rag = LightRAG(
            working_dir=working_dir,
            llm_model_func=_llm_model_func,
            embedding_func=_create_embedding_func(),
            llm_model_name=LLM_MODEL,
        )

    def insert(self, text: str) -> str:
        """
        Insert text into the knowledge graph.

        Args:
            text: The text to insert and index.

        Returns:
            The document ID(s) of the inserted content.

        Raises:
            Exception: On API or processing errors.
        """
        try:
            return self._rag.insert(text)
        except Exception as e:
            raise RuntimeError(f"Insert failed: {e}") from e

    def query(self, text: str, mode: str = "hybrid") -> str:
        """
        Query the knowledge graph and generate a response.

        Args:
            text: The query text.
            mode: Retrieval mode - "naive", "local", "global", "hybrid", "mix", or "bypass".
                  Defaults to "hybrid".

        Returns:
            The generated response string.

        Raises:
            Exception: On API or processing errors.
        """
        try:
            param = QueryParam(mode=mode)
            return self._rag.query(text, param=param)
        except Exception as e:
            raise RuntimeError(f"Query failed: {e}") from e
