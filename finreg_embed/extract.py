"""Stage 1 — Extract corpus from OpenSearch.

Uses Point-in-Time + search_after (consistent snapshot, no scroll-context
pressure on the cluster) and a checkpoint file so an interrupted export
resumes instead of restarting.

Run:  python -m finreg_embed.extract [--config config.yaml] [--fresh]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from .config import load_config
from .utils import append_jsonl, get_logger, os_client

log = get_logger("extract")


def _doc_to_row(hit: dict[str, Any], text_fields: list[str],
                title_field: Optional[str], meta_fields: list[str]) -> Optional[dict[str, Any]]:
    src = hit.get("_source", {})
    parts = [str(src[f]).strip() for f in text_fields if src.get(f)]
    text = "\n\n".join(parts)
    if not text:
        return None
    return {
        "_id": hit["_id"],
        "title": str(src.get(title_field, "")).strip() if title_field else "",
        "text": text,
        "meta": {f: src[f] for f in meta_fields if f in src},
    }


def _load_checkpoint(path: Path) -> Optional[dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save_checkpoint(path: Path, pit_id: str, search_after: list[Any], count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"pit_id": pit_id, "search_after": search_after, "count": count}),
        encoding="utf-8")


def run(config_path: str = "config.yaml", fresh: bool = False) -> None:
    cfg = load_config(config_path)
    ex = cfg.extract
    client = os_client(cfg.opensearch)

    out = Path(ex.output_path)
    ckpt_path = Path(ex.checkpoint_path)

    ckpt = None if fresh else _load_checkpoint(ckpt_path)
    if fresh:
        out.unlink(missing_ok=True)
        ckpt_path.unlink(missing_ok=True)

    if ckpt:
        pit_id, search_after, count = ckpt["pit_id"], ckpt["search_after"], ckpt["count"]
        log.info("Resuming extraction at %d docs", count)
    else:
        out.unlink(missing_ok=True)
        pit = client.create_pit(index=ex.source_index,
                                keep_alive=ex.pit_keep_alive)
        pit_id, search_after, count = pit["pit_id"], None, 0
        log.info("Opened PIT on index %s", ex.source_index)

    query: dict[str, Any] = ex.query_filter or {"match_all": {}}

    try:
        while True:
            body: dict[str, Any] = {
                "size": ex.page_size,
                "query": query,
                "pit": {"id": pit_id, "keep_alive": ex.pit_keep_alive},
                # tiebreaker sort for stable pagination
                "sort": [{"_shard_doc": "asc"}],
                "_source": True,
            }
            if search_after:
                body["search_after"] = search_after

            resp = client.search(body=body)
            hits = resp["hits"]["hits"]
            if not hits:
                break
            pit_id = resp.get("pit_id", pit_id)

            rows = []
            for h in hits:
                row = _doc_to_row(h, ex.text_fields, ex.title_field, ex.meta_fields)
                if row:
                    rows.append(row)
            count += append_jsonl(out, rows)
            search_after = hits[-1]["sort"]
            _save_checkpoint(ckpt_path, pit_id, search_after, count)

            if count % (ex.page_size * 20) < ex.page_size:
                log.info("Extracted %d docs...", count)
    finally:
        try:
            client.delete_pit(body={"pit_id": pit_id})
        except Exception:  # PIT may have expired; not fatal
            log.warning("Could not delete PIT (may already be expired)")

    ckpt_path.unlink(missing_ok=True)
    log.info("Done. %d documents → %s", count, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore checkpoint and restart the export")
    args = ap.parse_args()
    run(args.config, args.fresh)


if __name__ == "__main__":
    main()
