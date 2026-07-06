"""Typed configuration: config.yaml + FINREG_* env overrides."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field


class OpenSearchCfg(BaseModel):
    hosts: list[str]
    user: Optional[str] = None
    password: Optional[str] = None
    verify_certs: bool = True
    ca_certs: Optional[str] = None
    timeout: int = 60
    max_retries: int = 5


class ExtractCfg(BaseModel):
    source_index: str
    text_fields: list[str]
    title_field: Optional[str] = None
    meta_fields: list[str] = Field(default_factory=list)
    query_filter: Optional[dict[str, Any]] = None
    page_size: int = 500
    pit_keep_alive: str = "5m"
    output_path: str = "data/corpus.jsonl"
    checkpoint_path: str = "data/.extract_checkpoint.json"


class DatasetCfg(BaseModel):
    corpus_path: str
    output_dir: str = "data"
    chunk_size_tokens: int = 350
    chunk_overlap_tokens: int = 50
    min_chunk_chars: int = 200
    query_log_path: Optional[str] = None
    synthetic_queries_per_chunk: int = 2
    max_chunks_for_synthesis: int = 20000
    llm_model: str = "claude-sonnet-4-6"
    llm_max_concurrency: int = 8
    domain_prompt: str = ""
    base_model: str = "Snowflake/snowflake-arctic-embed-l-v2.0"
    negatives_per_query: int = 6
    bm25_candidates: int = 50
    dense_candidates: int = 50
    negative_rank_range: tuple[int, int] = (4, 40)
    dedup_threshold: float = 0.95
    dev_fraction: float = 0.05
    test_fraction: float = 0.05
    seed: int = 42


class TrainCfg(BaseModel):
    base_model: str
    output_dir: str
    epochs: int = 1
    per_device_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    max_seq_length: int = 512
    fp16: bool = True
    bf16: bool = False
    matryoshka_dims: Optional[list[int]] = None
    eval_steps: int = 250
    save_steps: int = 250
    logging_steps: int = 25
    seed: int = 42


class EvaluateCfg(BaseModel):
    test_path: str = "data/test.jsonl"
    corpus_path: str = "data/corpus_chunks.jsonl"
    batch_size: int = 64
    ndcg_gate: bool = True


class ReindexCfg(BaseModel):
    model_path: str
    target_index_prefix: str
    alias: str
    mode: str = "in_memory"          # in_memory | on_disk
    embedding_dim: int = 1024
    space_type: str = "innerproduct"
    engine: str = "faiss"
    ef_construction: int = 256
    m: int = 32
    compression_level: str = "16x"   # on_disk only
    oversample_factor: float = 2.0   # on_disk only (query-time rescore)
    derived_source: bool = True
    number_of_shards: int = 2
    number_of_replicas: int = 1
    bulk_batch_size: int = 200
    embed_batch_size: int = 64
    keep_old_indices: int = 2


class Config(BaseModel):
    opensearch: OpenSearchCfg
    extract: ExtractCfg
    dataset: DatasetCfg
    train: TrainCfg
    evaluate: EvaluateCfg
    reindex: ReindexCfg


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """FINREG_SECTION__FIELD=value overrides; JSON-decoded when possible."""
    for key, value in os.environ.items():
        if not key.startswith("FINREG_"):
            continue
        path = key[len("FINREG_"):].lower().split("__")
        node = raw
        for part in path[:-1]:
            node = node.setdefault(part, {})
        try:
            node[path[-1]] = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            node[path[-1]] = value
    return raw


@lru_cache(maxsize=1)
def load_config(path: str = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw = _apply_env_overrides(raw)
    return Config.model_validate(raw)
