# Data formats

You do not need to hand-prepare anything if you run the pipeline end-to-end —
stage 1 reads your OpenSearch index and stage 2 produces the training files.
The contracts below exist so you can inject your own data at any entry point.

## 1. Corpus (output of `extract`, input to `build_dataset`)

`data/corpus.jsonl` — one JSON object per line:

```json
{"_id": "doc-123", "title": "MaRisk AT 9", "text": "full document text", "meta": {"language": "de"}}
```

## 2. Query logs (optional, highest-value input)

`{"query": "...", "clicked_doc_id": "doc-123"}` per line. Point
`dataset.query_log_path` at the file. Real click data always beats synthetic
queries and is used preferentially.

## 3. Training rows (input to `train`)

`data/train.jsonl` / `dev.jsonl` / `test.jsonl`:

```json
{"query": "Anforderungen Auslagerungsmanagement MaRisk AT 9",
 "positive": "full passage text that answers the query",
 "negatives": ["hard negative passage 1", "hard negative passage 2"],
 "doc_id": "doc-123"}
```

If you already have labeled pairs (annotations, relevance judgments, click
data), write this file yourself and jump straight to `python -m finreg_embed.train`.

Quality rules that matter:

- `positive` / `negatives` are raw passage text, not IDs.
- Every row needs at least one negative; negatives must be **hard**
  (same topic, wrong answer). Random negatives teach almost nothing with
  MultipleNegativesRankingLoss at these batch sizes.
- Keep passages under `train.max_seq_length` tokens (default 512) or they
  are silently truncated.
- Queries should look like real user input, in the right language
  (German queries for German passages).
- Do not add instruction prefixes like `"query: "` manually — prompt
  handling for the base model is done in code.
- The split is by `doc_id`, not by row, to prevent train/test leakage.
