"""Example: query the new index with the fine-tuned model (hybrid-ready).

Run:  python -m finreg_embed.search_example "Anforderungen an das Auslagerungsmanagement nach MaRisk"
"""
from __future__ import annotations

import sys

from .config import load_config
from .utils import os_client


def search(query: str, k: int = 10, config_path: str = "config.yaml") -> None:
    from sentence_transformers import SentenceTransformer

    cfg = load_config(config_path)
    rx = cfg.reindex
    model = SentenceTransformer(rx.model_path, trust_remote_code=True)

    vec = model.encode([query], normalize_embeddings=True,
                       convert_to_numpy=True)[0][:rx.embedding_dim].tolist()

    client = os_client(cfg.opensearch)
    knn: dict = {"vector": vec, "k": k}
    if rx.mode == "on_disk":
        # two-phase search: oversample on quantized vectors, rescore the
        # candidates against full-precision vectors from disk
        knn["rescore"] = {"oversample_factor": rx.oversample_factor}
    body = {
        "size": k,
        "_source": ["doc_id", "chunk_id", "text"],
        "query": {"knn": {"embedding": knn}},
    }
    resp = client.search(index=rx.alias, body=body)
    for hit in resp["hits"]["hits"]:
        text = hit["_source"]["text"].replace("\n", " ")[:160]
        print(f"{hit['_score']:.4f}  {hit['_source']['doc_id']}  {text}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m finreg_embed.search_example "your query"')
    search(sys.argv[1])


if __name__ == "__main__":
    main()
