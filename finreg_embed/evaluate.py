"""Stage 4 — Evaluate base vs fine-tuned model on the held-out test split.

Retrieval is evaluated against the FULL chunk corpus (realistic setting),
not just the test rows. Writes eval_report.json used by reindex --require-eval
as a deployment gate.

Run:  python -m finreg_embed.evaluate [--config config.yaml]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .utils import get_logger, read_jsonl

log = get_logger("evaluate")


def _build_evaluator(test_path: str, corpus_path: str, batch_size: int):
    from sentence_transformers.evaluation import InformationRetrievalEvaluator

    corpus = {c["chunk_id"]: c["text"] for c in read_jsonl(corpus_path)}
    text_to_id = {}
    for cid, text in corpus.items():
        text_to_id.setdefault(text, cid)

    queries, relevant = {}, {}
    missing = 0
    for i, r in enumerate(read_jsonl(test_path)):
        cid = text_to_id.get(r["positive"])
        if cid is None:
            missing += 1
            continue
        qid = f"q{i}"
        queries[qid] = r["query"]
        relevant[qid] = {cid}
    if missing:
        log.warning("%d test positives not found in chunk corpus", missing)
    log.info("Evaluating %d queries against %d passages", len(queries),
             len(corpus))

    return InformationRetrievalEvaluator(
        queries=queries, corpus=corpus, relevant_docs=relevant,
        name="test", batch_size=batch_size,
        ndcg_at_k=[10], mrr_at_k=[10], accuracy_at_k=[1, 5, 10],
        precision_recall_at_k=[10, 50], map_at_k=[10],
        show_progress_bar=True,
    )


def run(config_path: str = "config.yaml") -> None:
    from sentence_transformers import SentenceTransformer

    cfg = load_config(config_path)
    ev = cfg.evaluate
    evaluator = _build_evaluator(ev.test_path, ev.corpus_path, ev.batch_size)

    results = {}
    for label, path in [("base", cfg.train.base_model),
                        ("finetuned", cfg.train.output_dir)]:
        log.info("Scoring %s model: %s", label, path)
        model = SentenceTransformer(path, trust_remote_code=True)
        results[label] = {k: float(v) for k, v in evaluator(model).items()}
        del model

    key = "test_cosine_ndcg@10"
    base_ndcg = results["base"].get(key, 0.0)
    ft_ndcg = results["finetuned"].get(key, 0.0)
    report = {
        "metrics": results,
        "ndcg10_base": base_ndcg,
        "ndcg10_finetuned": ft_ndcg,
        "ndcg10_delta": ft_ndcg - base_ndcg,
        "passed_gate": ft_ndcg > base_ndcg,
    }
    Path("eval_report.json").write_text(json.dumps(report, indent=2))
    log.info("NDCG@10  base=%.4f  finetuned=%.4f  delta=%+.4f  gate=%s",
             base_ndcg, ft_ndcg, ft_ndcg - base_ndcg, report["passed_gate"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
