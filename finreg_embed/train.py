"""Stage 3 — Fine-tune the embedding model.

- MultipleNegativesRankingLoss over (anchor, positive, negative_1..k):
  in-batch negatives + the mined hard negatives.
- Optional MatryoshkaLoss wrapper so truncated vectors stay usable.
- InformationRetrievalEvaluator on the dev split runs during training;
  best checkpoint (NDCG@10) is what gets saved to output_dir.

Run:  python -m finreg_embed.train [--config config.yaml]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from datasets import Dataset

from .config import load_config
from .utils import get_logger, read_jsonl

log = get_logger("train")


def _to_hf_dataset(path: str, num_negs: int) -> Dataset:
    """Flatten rows to fixed columns: anchor, positive, negative_1..k."""
    records = []
    for r in read_jsonl(path):
        negs = r["negatives"][:num_negs]
        if len(negs) < num_negs:            # pad by repeating last negative
            negs = negs + [negs[-1]] * (num_negs - len(negs))
        rec = {"anchor": r["query"], "positive": r["positive"]}
        rec.update({f"negative_{i+1}": n for i, n in enumerate(negs)})
        records.append(rec)
    return Dataset.from_list(records)


def _ir_evaluator(dev_path: str, name: str):
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    queries, corpus, relevant = {}, {}, {}
    for i, r in enumerate(read_jsonl(dev_path)):
        qid, pid = f"q{i}", f"p{i}"
        queries[qid] = r["query"]
        corpus[pid] = r["positive"]
        relevant[qid] = {pid}
        for j, neg in enumerate(r["negatives"]):
            corpus[f"n{i}_{j}"] = neg
    return InformationRetrievalEvaluator(
        queries=queries, corpus=corpus, relevant_docs=relevant,
        name=name, ndcg_at_k=[10], mrr_at_k=[10], accuracy_at_k=[1, 5],
        precision_recall_at_k=[10], map_at_k=[10], show_progress_bar=True,
    )


def _run_meta(cfg_train) -> dict:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        sha = "nogit"
    cfg_hash = hashlib.sha256(
        json.dumps(cfg_train.model_dump(), sort_keys=True, default=str)
        .encode()).hexdigest()[:8]
    return {"git_sha": sha, "config_hash": cfg_hash}


def run(config_path: str = "config.yaml") -> None:
    from sentence_transformers import (SentenceTransformer,
                                       SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    from sentence_transformers.losses import (MatryoshkaLoss,
                                              MultipleNegativesRankingLoss)
    from sentence_transformers.training_args import BatchSamplers

    cfg = load_config(config_path)
    tr = cfg.train
    ds_cfg = cfg.dataset
    out_dir = Path(tr.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading base model %s", tr.base_model)
    model = SentenceTransformer(tr.base_model, trust_remote_code=True)
    model.max_seq_length = tr.max_seq_length

    num_negs = ds_cfg.negatives_per_query
    train_ds = _to_hf_dataset(f"{ds_cfg.output_dir}/train.jsonl", num_negs)
    log.info("Train rows: %d", len(train_ds))

    loss = MultipleNegativesRankingLoss(model)
    if tr.matryoshka_dims:
        loss = MatryoshkaLoss(model, loss, matryoshka_dims=tr.matryoshka_dims)
        log.info("MatryoshkaLoss enabled: dims=%s", tr.matryoshka_dims)

    evaluator = _ir_evaluator(f"{ds_cfg.output_dir}/dev.jsonl", "dev")

    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=tr.epochs,
        per_device_train_batch_size=tr.per_device_batch_size,
        gradient_accumulation_steps=tr.gradient_accumulation_steps,
        learning_rate=tr.learning_rate,
        warmup_ratio=tr.warmup_ratio,
        fp16=tr.fp16 and not tr.bf16,
        bf16=tr.bf16,
        # keep in-batch negatives clean: no duplicate anchors in a batch
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="steps",
        eval_steps=tr.eval_steps,
        save_strategy="steps",
        save_steps=tr.save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_dev_cosine_ndcg@10",
        greater_is_better=True,
        logging_steps=tr.logging_steps,
        seed=tr.seed,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_ds,
        loss=loss, evaluator=evaluator,
    )
    trainer.train()

    model.save_pretrained(str(out_dir))
    meta = _run_meta(tr)
    meta["base_model"] = tr.base_model
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Saved fine-tuned model → %s  (%s)", out_dir, meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
