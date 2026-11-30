from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial

from lightrag import LightRAG
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc

from parallax.config import Config


def language_model(config: Config) -> Callable[..., Awaitable[str]]:
    return partial(
        openai_complete_if_cache,
        config.llm_model,
        base_url=f"{config.llm_endpoint}/v1",
        api_key="EMPTY",
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_rag(config: Config, llm: Callable[..., Awaitable[str]]) -> LightRAG:
    return LightRAG(
        working_dir=config.index_dir,
        llm_model_name=config.llm_model,
        addon_params={"entity_type_prompt_file": "parallax.yml"},
        llm_model_func=llm,
        enable_llm_cache=False,
        embedding_func=EmbeddingFunc(
            embedding_dim=config.encoder_dim,
            max_token_size=config.encoder_max_tokens,
            model_name=config.encoder_model,
            func=partial(openai_embed.func, model=config.encoder_model, base_url=f"{config.encoder_endpoint}/v1", api_key="EMPTY"),
        ),
    )


def storages(rag: LightRAG) -> list:
    return [
        rag.llm_response_cache,
        rag.text_chunks,
        rag.full_docs,
        rag.full_entities,
        rag.full_relations,
        rag.entity_chunks,
        rag.relation_chunks,
        rag.entities_vdb,
        rag.relationships_vdb,
        rag.chunks_vdb,
        rag.chunk_entity_relation_graph,
        rag.doc_status,
    ]
