"""Stage 5 — Roll the fine-tuned model into OpenSearch.

- Creates a fresh kNN index <prefix>-<timestamp> with an HNSW knn_vector field.
- Embeds all chunks with the fine-tuned model (client-side) and bulk-indexes
  them; partial bulk failures abort the job (no silently incomplete index).
- Atomically swaps the serving alias to the new index; keeps N old indices
  for instant rollback, deletes the rest.
- --require-eval refuses to deploy unless eval_report.json shows the
  fine-tuned model beat the base model.

Run:  python -m finreg_embed.reindex [--config config.yaml] [--require-eval]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from opensearchpy.helpers import bulk as os_bulk

from .config import load_config
from .utils import get_logger, os_client, read_jsonl

log = get_logger("reindex")


def _vector_field(cfg) -> dict:
    """OpenSearch 3.5+ vector mapping, driven by cfg.mode.

    in_memory (~<=10M vectors): faiss HNSW + fp16 scalar quantization.
        ~50% RAM vs fp32 and faster on 3.5 thanks to the bulk-SIMD path.
    on_disk (very large corpora): disk-based vector search with
        compression_level; recall recovered via two-phase rescoring
        (see oversample_factor in the query, src/search_example.py).
    """
    if cfg.mode == "on_disk":
        return {
            "type": "knn_vector",
            "dimension": cfg.embedding_dim,
            "space_type": cfg.space_type,
            "data_type": "float",
            "mode": "on_disk",
            "compression_level": cfg.compression_level,
        }
    return {
        "type": "knn_vector",
        "dimension": cfg.embedding_dim,
        "space_type": cfg.space_type,
        "method": {
            "name": "hnsw",
            "engine": cfg.engine,
            "parameters": {
                "encoder": {"name": "sq", "parameters": {"type": "fp16"}},
                "ef_construction": cfg.ef_construction,
                "m": cfg.m,
            },
        },
    }


def _index_body(cfg) -> dict:
    index_settings: dict = {
        "knn": True,
        "number_of_shards": cfg.number_of_shards,
        "number_of_replicas": cfg.number_of_replicas,
        "refresh_interval": "-1",   # re-enabled after bulk
    }
    if cfg.derived_source:
        # 3.x GA: reconstruct vectors from the index instead of _source
        # -> ~3x storage reduction, much faster cold starts
        index_settings["knn.derived_source.enabled"] = True
    return {
        "settings": {"index": index_settings},
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "text": {"type": "text"},
                "meta": {"type": "object", "enabled": True},
                "embedding": _vector_field(cfg),
            }
        },
    }


def _check_eval_gate() -> None:
    report_path = Path("eval_report.json")
    if not report_path.exists():
        raise SystemExit("--require-eval set but eval_report.json missing; "
                         "run `python -m finreg_embed.evaluate` first.")
    report = json.loads(report_path.read_text())
    if not report.get("passed_gate"):
        raise SystemExit(
            f"Deployment gate FAILED: NDCG@10 finetuned="
            f"{report['ndcg10_finetuned']:.4f} <= base="
            f"{report['ndcg10_base']:.4f}. Not reindexing.")
    log.info("Eval gate passed (ΔNDCG@10 = %+.4f)", report["ndcg10_delta"])


def _swap_alias(client, alias: str, new_index: str) -> None:
    actions = [{"add": {"index": new_index, "alias": alias}}]
    if client.indices.exists_alias(name=alias):
        for old in client.indices.get_alias(name=alias):
            if old != new_index:
                actions.insert(0, {"remove": {"index": old, "alias": alias}})
    client.indices.update_aliases(body={"actions": actions})
    log.info("Alias %s → %s (atomic)", alias, new_index)


def _prune_old(client, prefix: str, keep: int, current: str) -> None:
    try:
        indices = sorted(client.indices.get(index=f"{prefix}-*").keys())
    except Exception:
        return
    candidates = [i for i in indices if i != current]
    for idx in candidates[:-keep] if keep else candidates:
        log.info("Deleting old index %s", idx)
        client.indices.delete(index=idx)


def run(config_path: str = "config.yaml", require_eval: bool = False) -> None:
    from sentence_transformers import SentenceTransformer

    cfg = load_config(config_path)
    rx = cfg.reindex

    if require_eval:
        _check_eval_gate()

    client = os_client(cfg.opensearch)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    new_index = f"{rx.target_index_prefix}-{stamp}"
    client.indices.create(index=new_index, body=_index_body(rx))
    log.info("Created index %s (dim=%d, mode=%s, %s, shards=%d)", new_index,
             rx.embedding_dim, rx.mode, rx.space_type, rx.number_of_shards)

    log.info("Loading model %s", rx.model_path)
    model = SentenceTransformer(rx.model_path, trust_remote_code=True)

    chunks_path = f"{cfg.dataset.output_dir}/corpus_chunks.jsonl"
    batch: list[dict] = []
    total = 0

    def _flush(batch: list[dict]) -> int:
        texts = [b["text"] for b in batch]
        embs = model.encode(texts, batch_size=rx.embed_batch_size,
                            normalize_embeddings=True, convert_to_numpy=True)
        if embs.shape[1] > rx.embedding_dim:      # matryoshka truncation
            embs = embs[:, :rx.embedding_dim]
            norms = (embs ** 2).sum(axis=1, keepdims=True) ** 0.5
            embs = embs / norms
        actions = ({
            "_index": new_index, "_id": b["chunk_id"],
            "doc_id": b["doc_id"], "chunk_id": b["chunk_id"],
            "text": b["text"], "meta": b.get("meta", {}),
            "embedding": emb.tolist(),
        } for b, emb in zip(batch, embs))
        ok, errors = os_bulk(client, actions, chunk_size=rx.bulk_batch_size,
                             raise_on_error=False, request_timeout=180)
        if errors:
            raise SystemExit(f"Bulk indexing had {len(errors)} failures — "
                             f"aborting. First: {errors[0]}")
        return ok

    for chunk in read_jsonl(chunks_path):
        batch.append(chunk)
        if len(batch) >= rx.bulk_batch_size * 4:
            total += _flush(batch)
            batch = []
            if total % 10000 < rx.bulk_batch_size * 4:
                log.info("Indexed %d chunks...", total)
    if batch:
        total += _flush(batch)

    client.indices.put_settings(index=new_index,
                                body={"index": {"refresh_interval": "1s"}})
    client.indices.refresh(index=new_index)

    count = client.count(index=new_index)["count"]
    log.info("Indexed %d chunks (count check: %d)", total, count)
    if count != total:
        raise SystemExit(f"Count mismatch: sent {total}, index has {count}")

    _swap_alias(client, rx.alias, new_index)
    _prune_old(client, rx.target_index_prefix, rx.keep_old_indices, new_index)
    log.info("Done. Query via alias '%s' with a knn query on 'embedding'.",
             rx.alias)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--require-eval", action="store_true",
                    help="refuse to deploy unless eval gate passed")
    args = ap.parse_args()
    run(args.config, args.require_eval)


if __name__ == "__main__":
    main()
