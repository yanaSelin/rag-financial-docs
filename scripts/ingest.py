"""CLI script to ingest PDFs into ChromaDB.

Usage:
    # Ingest all PDFs in data/pdfs/
    python scripts/ingest.py

    # Ingest a single document
    python scripts/ingest.py --doc AAPL_2022_10K

    # Delete a document from the index
    python scripts/ingest.py --delete AAPL_2021_10K

    # List all indexed documents
    python scripts/ingest.py --list
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

# Allow running from project root: python scripts/ingest.py
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_service import IngestionLLMService
from ingestor import Ingestor
from llm import LLMClient
from vector_store import VectorStore

load_dotenv()
logger = logging.getLogger(__name__)


def main() -> None:
    """Entry point for the ingest CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--doc", metavar="DOC_ID", help="Ingest a single document by name (without .pdf)")
    group.add_argument("--delete", metavar="DOC_ID", help="Remove a document from the index")
    group.add_argument("--list", action="store_true", help="List all indexed documents")
    group.add_argument("--gc", action="store_true", help="Delete unreachable chunks (stale versions)")
    parser.add_argument("--pdf-dir", default="data/pdfs", help="Directory containing PDFs (default: data/pdfs)")
    args = parser.parse_args()

    llm = LLMClient()
    store = VectorStore(llm=llm)
    svc = IngestionLLMService(llm)
    ingestor = Ingestor(svc=svc, store=store)

    if args.gc:
        removed = store.gc()
        logger.info("GC complete: %d stale chunks removed", removed)
        return

    if args.list:
        docs = store.indexed_docs()
        if docs:
            print(f"Indexed documents ({len(docs)}):")
            for d in docs:
                print(f"  {d}")
        else:
            print("No documents indexed yet.")
        return

    if args.delete:
        store.delete(args.delete)
        logger.info("Deleted %s from index", args.delete)
        return

    pdf_dir = Path(args.pdf_dir)
    if not pdf_dir.exists():
        logger.error("PDF directory not found: %s — run scripts/download_data.py first", pdf_dir)
        sys.exit(1)

    if args.doc:
        pdf_path = pdf_dir / f"{args.doc}.pdf"
        if not pdf_path.exists():
            logger.error("File not found: %s", pdf_path)
            sys.exit(1)
        print(f"\nPlanned: 1 document(s)\n  [ ] {args.doc}\n")
        print(f"[1/1] {args.doc} ...", flush=True)
        count = ingestor.ingest(pdf_path)
        print(f"[1/1] {args.doc} — {count} chunks")
        return

    # Default: ingest all PDFs in the directory
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        logger.warning("No PDF files found in %s", pdf_dir)
        return

    n = len(pdfs)
    print(f"\nPlanned: {n} document(s)")
    for pdf in pdfs:
        print(f"  [ ] {pdf.stem}")
    print()

    total = 0
    for i, pdf_path in enumerate(pdfs, 1):
        print(f"[{i}/{n}] {pdf_path.stem} ...", flush=True)
        count = ingestor.ingest(pdf_path)
        total += count
        print(f"[{i}/{n}] {pdf_path.stem} — {count} chunks", flush=True)

    print(f"\nDone: {total} chunks across {n} documents")


if __name__ == "__main__":
    main()
