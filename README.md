# finreg-embed — Domain Embedding Fine-Tuning Pipeline (OpenSearch → Training → Re-Index)

Production pipeline to fine-tune an open-weights embedding model on your own
OpenSearch corpus (financial supervisory / regulatory domain) and roll the new
model back into OpenSearch with zero-downtime alias swap.

## Why this design

- **Cohere embed-v4 cannot be fine-tuned locally** (API-only weights). What
  you *can* fine-tune are open models. The default base model here is
  `Snowflake/snowflake-arctic-embed-l-v2.0` — open weights, multilingual
  (works for German + English regulatory text: BaFin, EBA, MaRisk, CRR,
  Solvency II, ...), strong retrieval baseline, and Apache-2.0 licensed.
  You can swap in `intfloat/multilingual-e5-large` or `BAAI/bge-m3` via config.
- Training signal comes from **your own index**: passages are extracted from
  OpenSearch, queries are (a) taken from real query logs if you have them and
  (b) synthetically generated per passage with an LLM using a domain-specific
  prompt, then **hard negatives** are mined with both BM25 (OpenSearch) and
  the base dense model. Hard negatives are what actually teach the model your
  terminology distinctions (e.g. "Großkredit" vs "Millionenkredit",
  "Eigenmittel" vs "Eigenkapital", MaRisk AT 4.3 vs BAIT).
- Loss: **MultipleNegativesRankingLoss** with explicit hard negatives, plus
  optional **MatryoshkaLoss** so you can truncate vectors (1024 → 512/256)
  for cheaper ANN in OpenSearch.

## Pipeline stages

```
1. extract    OpenSearch (PIT + search_after, resumable)  → data/corpus.jsonl
2. dataset    chunking → query-gen (logs + LLM) → hard-negative mining
              → data/train.jsonl, data/dev.jsonl, data/test.jsonl
3. train      sentence-transformers v3 Trainer, fp16, IR eval during training
              → models/finreg-arctic-l-v2/
4. evaluate   base vs fine-tuned on held-out test set (NDCG@10, MRR@10, R@50)
5. reindex    embed corpus with new model → new kNN index → atomic alias swap
```

Each stage is idempotent and checkpointed; you can re-run any stage alone.

## Install

```bash
pip install finreg-embed        # from PyPI
# or from source:
pip install -e .
```

This installs CLI commands for each stage: `finreg-extract`, `finreg-dataset`,
`finreg-train`, `finreg-eval`, `finreg-reindex`, `finreg-search`.

## Quick start

```bash
cp .env.example .env            # fill in OpenSearch + (optional) Anthropic creds

python -m finreg_embed.extract           # pull corpus from OpenSearch
python -m finreg_embed.build_dataset     # build train/dev/test with hard negatives
python -m finreg_embed.train             # fine-tune
python -m finreg_embed.evaluate          # compare base vs fine-tuned
python -m finreg_embed.reindex           # embed + bulk index + alias swap
```

Or via Docker:

```bash
docker build -t finreg-embed .
docker run --gpus all --env-file .env -v $PWD/data:/app/data -v $PWD/models:/app/models finreg-embed python -m finreg_embed.train
```

All knobs live in `config.yaml` (overridable per-field with env vars prefixed
`FINREG_`, e.g. `FINREG_TRAIN__EPOCHS=2`).

## Data contract

`extract` reads documents from your source index. Configure which fields hold
text in `config.yaml → extract.text_fields`. Everything downstream operates on:

```json
{"_id": "...", "title": "...", "text": "...", "meta": {...}}
```

Training rows (`build_dataset` output):

```json
{"query": "...", "positive": "...", "negatives": ["...", "..."]}
```

If you have **real user query logs**, drop them as JSONL
(`{"query": "...", "clicked_doc_id": "..."}`) and point
`dataset.query_log_path` at the file — real clicks always beat synthetic
queries and are used preferentially.

## Serving the fine-tuned model in OpenSearch

`reindex.py` embeds client-side and bulk-writes into a new kNN index, then
swaps the alias — this keeps ingestion under your control and works on any
OpenSearch ≥ 2.9. For query-time embedding you have two options:

1. **App-side** (recommended, simplest ops): host the model behind
   [text-embeddings-inference](https://github.com/huggingface/text-embeddings-inference)
   and embed queries in your search service.
2. **In-cluster**: register the model with OpenSearch ml-commons as a remote
   connector pointing at your TEI endpoint and use a `neural` query clause —
   no app changes, but adds cluster-side dependency.

## Further docs

- `docs/DATA_FORMAT.md` — data contracts for every stage (corpus, query logs, training rows)
- `docs/SCALING.md` — dimension/quantization choices for OpenSearch 3.5/3.6 (1M vs 500M vectors)

## Production notes

- Extraction uses Point-in-Time + `search_after` (never scroll) → consistent
  snapshot, resumable via `data/.extract_checkpoint.json`.
- All OpenSearch calls: retries with exponential backoff, timeouts, bulk with
  error accounting; the job fails loudly on partial bulk failures.
- Train/dev/test split is by **document**, not by pair, to prevent leakage.
- `evaluate.py` gates deployment: `reindex.py --require-eval` refuses to run
  unless the fine-tuned model beats the base model on NDCG@10.
- Alias swap is atomic (`_aliases` with remove+add in one call); the old index
  is kept for instant rollback.
- Model artifacts are versioned by config hash + git SHA + timestamp.
