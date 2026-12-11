"""Application settings, read from environment variables and a local .env file."""

import re

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    database_url: str = 'postgresql://ttd:ttd@localhost:5433/ttd'

    embed_model: str = 'intfloat/multilingual-e5-large'
    fastembed_cache_path: str | None = './.cache/fastembed'

    fts_config: str = 'simple'

    # Retrieval (Day 2)
    candidates: int = 30  # rows fetched from each list before fusion
    keyword_max_doc_freq: float = (
        0.25  # keyword search ignores words found in more chunks than this share
    )
    rrf_k: int = 60
    rerank_model: str = 'BAAI/bge-reranker-v2-m3-int8'
    rerank_top_n: int = 20  # how many fused hits the reranker scores

    chunk_target_tokens: int = 350
    chunk_overlap_tokens: int = 50
    max_upload_mb: int = 10

    # Any OpenAI-compatible endpoint (commercial provider, Ollama, LM Studio, Unsloth Studio...)
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_timeout_seconds: float = 120.0

    # Evaluation (Day 3): the judge may be a different, stronger model than the generator.
    # Each judge value falls back to the matching LLM_* value when it is empty.
    judge_llm_base_url: str | None = None
    judge_llm_api_key: str | None = None
    judge_llm_model: str | None = None
    # Optional prices in your currency per million tokens, used to report cost per query.
    llm_price_in_per_mtok: float = 0.0
    llm_price_out_per_mtok: float = 0.0

    # MCP server (Day 4)
    mcp_allow_save: bool = True  # False hides the save_note tool from MCP clients

    # Agent (Day 5)
    agent_route: bool = True  # False skips the route step and always searches
    agent_verify: bool = True  # False skips the verify step (faster, no support check)
    agent_rerank: bool = True  # rerank the merged candidates with the cross-encoder
    agent_retry_on_abstain: bool = True  # if nothing was found, rewrite the queries once more
    agent_max_attempts: int = 2  # answer attempts per question: the first try plus one retry
    agent_max_queries: int = 3  # search queries per attempt
    agent_top_k: int = 6  # chunks handed to the generator
    agent_candidates_per_query: int = 20  # hits per query before merging
    agent_max_answer_tokens: int = 500
    agent_history_messages: int = 6  # earlier chat messages the agent can see

    # Web UI (Day 6)
    max_upload_files: int = 10  # files accepted in one upload
    demo_mode: bool = False  # public demo: no upload, delete or save; rate and spend limits
    demo_session_min_interval_seconds: float = 3.0  # shortest gap between two questions
    demo_session_queries_per_hour: int = 30  # per browser session
    demo_daily_queries: int = 300  # all visitors together, per UTC day
    demo_daily_spend_cap: float = 2.0  # in your currency; 0 turns the cap off (needs LLM_PRICE_*)

    # Tracing (Day 5). LangSmith sends questions and document text to its cloud: keep it off
    # unless the corpus is something you are happy to send there.
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = 'talk_to_documents'
    langsmith_endpoint: str | None = None

    # Contextual retrieval (Day 2): an LLM writes a short context for every chunk at ingest time
    contextual: bool = False
    context_model: str | None = None  # empty means: use llm_model
    context_max_doc_tokens: int = 6000
    context_max_output_tokens: int = 120
    context_max_chunks_per_doc: int = 300
    context_cache_path: str = './.cache/contexts.jsonl'

    @field_validator(
        'llm_base_url',
        'llm_api_key',
        'llm_model',
        'context_model',
        'judge_llm_base_url',
        'judge_llm_api_key',
        'judge_llm_model',
        'langsmith_api_key',
        'langsmith_endpoint',
        mode='before',
    )
    @classmethod
    def _empty_string_is_none(cls, value: object) -> object:
        # An empty `CONTEXT_MODEL=` line in .env should mean "not set".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator('fts_config')
    @classmethod
    def _check_fts_config(cls, value: str) -> str:
        # Used as a regconfig name in SQL (always passed as a parameter); keep it simple anyway.
        if not re.fullmatch(r'[a-z_]+', value):
            raise ValueError('FTS_CONFIG must contain only lowercase letters and underscores')
        return value


settings = Settings()
