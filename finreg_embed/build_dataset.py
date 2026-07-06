"""Stage 2 — Build the training dataset from the extracted corpus.

Steps:
  1. Chunk documents into passages           → data/corpus_chunks.jsonl
  2. Collect queries:
       a. real query logs (preferred)          {"query", "clicked_doc_id"}
       b. synthetic queries per chunk via LLM (domain-steered prompt)
  3. Mine hard negatives per (query, positive):
       BM25 candidates from OpenSearch  +  dense candidates from base model,
       keep ranks in [lo, hi], drop near-duplicates of the positive
  4. Split by DOCUMENT id → data/train.jsonl, dev.jsonl, test.jsonl

Run:  python -m finreg_embed.build_dataset [--config config.yaml] [--skip-synthesis]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import DatasetCfg, load_config
from .utils import get_logger, os_client, read_jsonl, write_jsonl

log = get_logger("dataset")

# ----------------------------------------------------------------------
# 1. Chunking
# ----------------------------------------------------------------------

_WS = re.compile(r"\s+")


def _tokenize_ws(text: str) -> list[str]:
    return _WS.split(text.strip())


def chunk_document(doc: dict[str, Any], size: int, overlap: int,
                   min_chars: int) -> list[dict[str, Any]]:
    """Sliding-window chunking on whitespace tokens; keeps title as prefix."""
    tokens = _tokenize_ws(doc["text"])
    if not tokens:
        return []
    chunks = []
    step = max(size - overlap, 1)
    for i, start in enumerate(range(0, len(tokens), step)):
        piece = " ".join(tokens[start:start + size])
        if len(piece) < min_chars and start > 0:
            continue
        body = f"{doc['title']}\n{piece}" if doc.get("title") else piece
        chunks.append({
            "chunk_id": f"{doc['_id']}::{i}",
            "doc_id": doc["_id"],
            "text": body,
            "meta": doc.get("meta", {}),
        })
        if start + size >= len(tokens):
            break
    return chunks


# ----------------------------------------------------------------------
# 2a. Queries from logs
# ----------------------------------------------------------------------

def queries_from_logs(path: str, chunks_by_doc: dict[str, list[dict]]) -> list[dict]:
    """Map clicked doc → best chunk (first chunk heuristic; refine if you
    log passage-level clicks)."""
    out = []
    for row in read_jsonl(path):
        q, doc_id = row.get("query", "").strip(), row.get("clicked_doc_id")
        if not q or doc_id not in chunks_by_doc:
            continue
        out.append({"query": q, "positive_chunk": chunks_by_doc[doc_id][0],
                    "source": "log"})
    log.info("Loaded %d query-log pairs", len(out))
    return out


# ----------------------------------------------------------------------
# 2b. Synthetic queries via LLM
# ----------------------------------------------------------------------

_SYNTH_SYSTEM = (
    "You generate realistic search queries for retrieval training data. "
    "Respond ONLY with a JSON array of strings, no markdown, no preamble."
)

_SYNTH_TEMPLATE = """{domain_prompt}

Passage:
\"\"\"{passage}\"\"\"

Write {n} diverse search queries that this passage answers well.
Rules:
- match the passage language (German passage -> German queries)
- vary style: short keyword query, natural question, jargon/abbreviation form
- do NOT copy long spans from the passage
Respond only with a JSON array of {n} strings."""


def _gen_queries_for_chunk(client, cfg: DatasetCfg, chunk: dict) -> list[dict]:
    prompt = _SYNTH_TEMPLATE.format(
        domain_prompt=cfg.domain_prompt.strip(),
        passage=chunk["text"][:4000],
        n=cfg.synthetic_queries_per_chunk,
    )
    try:
        resp = client.messages.create(
            model=cfg.llm_model,
            max_tokens=500,
            system=_SYNTH_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        text = re.sub(r"```(?:json)?|```", "", text).strip()
        queries = json.loads(text)
        return [{"query": q.strip(), "positive_chunk": chunk, "source": "synthetic"}
                for q in queries if isinstance(q, str) and len(q.strip()) > 3]
    except Exception as exc:
        log.warning("Synthesis failed for %s: %s", chunk["chunk_id"], exc)
        return []


def synthesize_queries(cfg: DatasetCfg, chunks: list[dict]) -> list[dict]:
    import anthropic  # requires ANTHROPIC_API_KEY in env
    client = anthropic.Anthropic()

    rng = random.Random(cfg.seed)
    pool = chunks if len(chunks) <= cfg.max_chunks_for_synthesis else \
        rng.sample(chunks, cfg.max_chunks_for_synthesis)

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=cfg.llm_max_concurrency) as pool_exec:
        futures = [pool_exec.submit(_gen_queries_for_chunk, client, cfg, c)
                   for c in pool]
        for i, fut in enumerate(as_completed(futures), 1):
            results.extend(fut.result())
            if i % 500 == 0:
                log.info("Synthesized queries for %d/%d chunks", i, len(pool))
    log.info("Generated %d synthetic queries", len(results))
    return results


# ----------------------------------------------------------------------
# 3. Hard negative mining (BM25 + dense)
# ----------------------------------------------------------------------

def _bm25_candidates(client, index: str, query: str, k: int) -> list[str]:
    body = {"size": k, "_source": False,
            "query": {"match": {"text": {"query": query}}}}
    try:
        resp = client.search(index=index, body=body)
        return [h["_id"] for h in resp["hits"]["hits"]]
    except Exception as exc:
        log.warning("BM25 mining failed: %s", exc)
        return []


def mine_hard_negatives(cfg: DatasetCfg, os_cfg, pairs: list[dict],
                        chunks: list[dict]) -> list[dict]:
    from sentence_transformers import SentenceTransformer

    log.info("Loading base model %s for dense mining", cfg.base_model)
    model = SentenceTransformer(cfg.base_model, trust_remote_code=True)

    chunk_texts = [c["text"] for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]
    id_to_idx = {cid: i for i, cid in enumerate(chunk_ids)}
    id_to_text = dict(zip(chunk_ids, chunk_texts))

    log.info("Embedding %d chunks with base model...", len(chunks))
    corpus_emb = model.encode(chunk_texts, batch_size=64, show_progress_bar=True,
                              normalize_embeddings=True, convert_to_numpy=True)

    # Temporary BM25 index over chunks
    client = os_client(os_cfg)
    tmp_index = "finreg-mine-tmp"
    if client.indices.exists(index=tmp_index):
        client.indices.delete(index=tmp_index)
    client.indices.create(index=tmp_index, body={
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"properties": {"text": {"type": "text"}}}})
    from opensearchpy.helpers import bulk as os_bulk
    os_bulk(client, ({"_index": tmp_index, "_id": c["chunk_id"],
                      "text": c["text"]} for c in chunks),
            chunk_size=500, request_timeout=120)
    client.indices.refresh(index=tmp_index)

    queries = [p["query"] for p in pairs]
    log.info("Embedding %d queries...", len(queries))
    q_emb = model.encode(queries, batch_size=128, show_progress_bar=True,
                         normalize_embeddings=True, convert_to_numpy=True,
                         prompt_name="query" if "arctic" in cfg.base_model.lower() else None)

    lo, hi = cfg.negative_rank_range
    rows = []
    for i, pair in enumerate(pairs):
        pos = pair["positive_chunk"]
        pos_doc = pos["doc_id"]

        sims = corpus_emb @ q_emb[i]
        dense_top = np.argsort(-sims)[:cfg.dense_candidates]
        dense_ids = [chunk_ids[j] for j in dense_top]

        bm25_ids = _bm25_candidates(client, tmp_index, pair["query"],
                                    cfg.bm25_candidates)

        # interleave dense + bm25 candidate ranks, keep [lo:hi]
        merged, seen = [], set()
        for cid in [x for pair_ids in zip(dense_ids, bm25_ids + [""] *
                    max(0, len(dense_ids) - len(bm25_ids))) for x in pair_ids if x]:
            if cid not in seen:
                seen.add(cid)
                merged.append(cid)
        candidates = merged[lo:hi]

        pos_emb = corpus_emb[id_to_idx[pos["chunk_id"]]]
        negatives = []
        for cid in candidates:
            if cid.split("::")[0] == pos_doc:      # same document → not a negative
                continue
            if float(corpus_emb[id_to_idx[cid]] @ pos_emb) >= cfg.dedup_threshold:
                continue                            # near-duplicate of positive
            negatives.append(id_to_text[cid])
            if len(negatives) >= cfg.negatives_per_query:
                break
        if not negatives:
            continue
        rows.append({"query": pair["query"], "positive": pos["text"],
                     "negatives": negatives, "doc_id": pos_doc,
                     "source": pair["source"]})
        if (i + 1) % 1000 == 0:
            log.info("Mined negatives for %d/%d pairs", i + 1, len(pairs))

    client.indices.delete(index=tmp_index)
    log.info("Kept %d training rows after mining", len(rows))
    return rows


# ----------------------------------------------------------------------
# 4. Split by document
# ----------------------------------------------------------------------

def split_by_doc(rows: list[dict], dev_frac: float, test_frac: float,
                 seed: int) -> tuple[list, list, list]:
    doc_ids = sorted({r["doc_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(doc_ids)
    n = len(doc_ids)
    n_test, n_dev = int(n * test_frac), int(n * dev_frac)
    test_docs = set(doc_ids[:n_test])
    dev_docs = set(doc_ids[n_test:n_test + n_dev])
    train, dev, test = [], [], []
    for r in rows:
        (test if r["doc_id"] in test_docs else
         dev if r["doc_id"] in dev_docs else train).append(r)
    return train, dev, test


# ----------------------------------------------------------------------

def run(config_path: str = "config.yaml", skip_synthesis: bool = False) -> None:
    cfg = load_config(config_path)
    ds = cfg.dataset
    out_dir = Path(ds.output_dir)

    docs = list(read_jsonl(ds.corpus_path))
    log.info("Loaded %d documents", len(docs))

    chunks: list[dict] = []
    for d in docs:
        chunks.extend(chunk_document(d, ds.chunk_size_tokens,
                                     ds.chunk_overlap_tokens, ds.min_chunk_chars))
    write_jsonl(out_dir / "corpus_chunks.jsonl", chunks)
    log.info("Chunked into %d passages", len(chunks))

    chunks_by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        chunks_by_doc[c["doc_id"]].append(c)

    pairs: list[dict] = []
    if ds.query_log_path and Path(ds.query_log_path).exists():
        pairs.extend(queries_from_logs(ds.query_log_path, chunks_by_doc))
    if not skip_synthesis:
        pairs.extend(synthesize_queries(ds, chunks))
    if not pairs:
        raise SystemExit("No query/positive pairs — provide query logs or "
                         "enable synthesis (ANTHROPIC_API_KEY).")

    rows = mine_hard_negatives(ds, cfg.opensearch, pairs, chunks)
    train, dev, test = split_by_doc(rows, ds.dev_fraction, ds.test_fraction,
                                    ds.seed)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "dev.jsonl", dev)
    write_jsonl(out_dir / "test.jsonl", test)
    log.info("Splits — train: %d  dev: %d  test: %d", len(train), len(dev),
             len(test))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--skip-synthesis", action="store_true",
                    help="use only query logs, no LLM calls")
    args = ap.parse_args()
    run(args.config, args.skip_synthesis)


if __name__ == "__main__":
    main()
