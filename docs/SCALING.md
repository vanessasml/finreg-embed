# Scaling: dimensions, quantization and index layout (OpenSearch 3.5 / 3.6)

Train once with Matryoshka (`train.matryoshka_dims: [1024, 512, 256]`) and
choose the dimension **per deployment at index time** — the same model
artifact serves every scenario. `reindex.py` truncates to
`reindex.embedding_dim` and re-normalizes; the same truncation happens
query-side.

## Scenario A — ~1M vectors

```yaml
reindex:
  mode: in_memory
  embedding_dim: 1024
  space_type: innerproduct
```

Mapping produced: faiss HNSW + **fp16 scalar quantization** — ~50% of fp32
memory (~2 GB of vectors at 1M×1024) and *faster* on 3.5 thanks to the bulk
SIMD path for FP16. Full quality headroom, no reason to truncate.

## Scenario B — ~500M vectors

```yaml
reindex:
  mode: on_disk
  embedding_dim: 256          # matryoshka truncation
  compression_level: "16x"    # try 32x on 3.6 (BBQ), validate first
  oversample_factor: 2.0
  number_of_shards: 24        # ~10-50M vectors per shard
```

Why: 500M × 256 × 4B ≈ 512 GB full precision. Dimension reduction alone
does not save you — stack disk-based search on top. At 16x only ~32 GB of
compressed representations must be memory-resident cluster-wide; recall is
recovered by two-phase rescoring (first pass on quantized vectors retrieves
`oversample_factor × k`, second pass rescores against full-precision vectors
from disk). Tune `oversample_factor` 1.5–5 against your eval set.

On 3.6, scalar quantization is the default for disk-based search and Lucene
BBQ enables 32x compression. With 256-dim vectors start at 16x — binary
quantization bites harder at low dimensionality — and let `evaluate.py`
decide: if 256 dims costs more than ~2 NDCG@10 points on your queries,
512 dims at 16x is often the better trade than 256 at 8x (same memory,
better geometry).

## Applies to both

- `space_type: innerproduct` — the pipeline L2-normalizes embeddings on both
  sides, so inner product ranks identically to cosine and skips query-time
  normalization.
- `derived_source: true` — vectors are reconstructed from the index instead
  of being stored in `_source`: ~3x storage reduction and much faster cold
  starts (GA in 3.x). At 500M vectors this is terabyte-scale.
- Expect ~1–3 NDCG@10 points decay going 1024 → 256 with Matryoshka training;
  domain fine-tuning usually recovers more than truncation costs. Measure on
  your data before committing.

## Ops notes for the 500M case

- Embedding 500M chunks on one GPU takes days: split `corpus_chunks.jsonl`
  into N slices and run the embed+bulk loop of `reindex.py` in parallel
  workers against the same target index — only the alias swap must run once.
- After bulk load, re-enable refresh (the job does this) and consider a
  force-merge to reduce segment count before serving.
- `ef_search` is the only recall knob you can turn without reindexing —
  tune it first.
