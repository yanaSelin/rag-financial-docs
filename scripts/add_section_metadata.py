"""Backfill section metadata on existing ChromaDB chunks.

Parses the TOC of each indexed PDF and updates every chunk's metadata with a
``section`` field (e.g. "income_statement", "notes", "md_a"). No re-embedding
or LLM calls — only ChromaDB metadata updates.

Usage::

    python scripts/add_section_metadata.py
    python scripts/add_section_metadata.py --dry-run   # preview without writing
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from rag_financial.llm import LLMClient
from rag_financial.toc_parser import SECTION_OTHER, parse_toc
from rag_financial.vector_store import VectorStore

logger = logging.getLogger(__name__)

PDF_DIR = Path("data/pdfs")


def backfill(dry_run: bool = False) -> None:
    """Scan all indexed documents, parse their TOC, and update chunk metadata.

    Args:
        dry_run: If True, log what would change but do not write to ChromaDB.
    """
    llm = LLMClient()
    store = VectorStore(llm=llm)

    indexed_docs = store.indexed_docs()
    if not indexed_docs:
        logger.error("No documents indexed. Run scripts/ingest.py first.")
        return

    logger.info("Indexed documents: %s", indexed_docs)

    total_updated = 0
    section_counter: Counter = Counter()

    for doc_id in sorted(indexed_docs):
        pdf_path = PDF_DIR / f"{doc_id}.pdf"
        if not pdf_path.exists():
            logger.warning("PDF not found for %s — skipping", doc_id)
            continue

        logger.info("Parsing TOC for %s ...", doc_id)
        page_map = parse_toc(pdf_path)

        result = store.query_chunks(
            where={"doc_id": {"$eq": doc_id}},
            include=["metadatas"],
        )
        ids = result["ids"]
        metadatas = result["metadatas"]

        if not ids:
            logger.warning("No chunks found for %s", doc_id)
            continue

        updated_ids: list[str] = []
        updated_metas: list[dict] = []
        already_correct = 0

        for chunk_id, meta in zip(ids, metadatas):
            page_num = meta.get("page", 0)
            section = page_map.get(page_num, SECTION_OTHER)
            if meta.get("section") == section:
                already_correct += 1
                continue
            new_meta = dict(meta)
            new_meta["section"] = section
            updated_ids.append(chunk_id)
            updated_metas.append(new_meta)
            section_counter[section] += 1

        logger.info(
            "%s: %d chunks to update, %d already correct",
            doc_id, len(updated_ids), already_correct,
        )

        if updated_ids and not dry_run:
            store.update_metadata_batch(updated_ids, updated_metas)

        total_updated += len(updated_ids)

    if dry_run:
        logger.info("DRY RUN — no changes written. Would update %d chunks.", total_updated)
    else:
        logger.info("Done. Updated %d chunks total.", total_updated)

    logger.info("Section distribution of updates: %s", dict(section_counter.most_common()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Backfill section metadata on ChromaDB chunks")
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing")
    args = parser.parse_args()
    backfill(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
