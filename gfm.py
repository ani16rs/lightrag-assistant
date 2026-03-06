"""
Backend module providing GraphFoundationModel - a wrapper around LightRAG.
"""

import os
import asyncio
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc
from lightrag.kg.shared_storage import initialize_pipeline_status
from utils import _require_openai_api_key
from configs import (
    LLM_MODEL,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    EMBEDDING_MAX_TOKEN_SIZE,
    WORKING_DIR,
)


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
        LLM_MODEL,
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
        """
        self._working_dir = working_dir
        
        if not os.path.exists(working_dir):
            os.makedirs(working_dir)

        self._rag = LightRAG(
            working_dir=working_dir,
            llm_model_func=_llm_model_func,
            embedding_func=_create_embedding_func(),
        )

    async def initialize(self):
        """
        REQUIRED: Initialize the async storage layers and pipeline status.
        Must be called before insert/query.
        """
        await self._rag.initialize_storages()
        await initialize_pipeline_status()

    async def insert(self, text: str) -> str:
        """
        Asynchronously insert text into the knowledge graph.
        """
        try:
            return await self._rag.ainsert(text)
        except Exception as e:
            raise RuntimeError(f"Insert failed: {e}") from e

    async def query(self, text: str, mode: str = "hybrid") -> str:
        """
        Asynchronously query the knowledge graph.
        """
        try:
            param = QueryParam(mode=mode)
            return await self._rag.aquery(text, param=param)
        except Exception as e:
            raise RuntimeError(f"Query failed: {e}") from e