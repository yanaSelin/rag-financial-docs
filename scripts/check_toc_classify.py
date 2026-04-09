"""Spot-check LLM TOC classification on one document.

Prints the classified TOC entries and a sample of the resulting page→section map
so you can verify correctness before re-ingesting.

Usage:
    python scripts/check_toc_classify.py
    python scripts/check_toc_classify.py --doc PEPSICO_2022_10K
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

import fitz
from ingestion_service import IngestionLLMService
from llm import LLMClient
from toc_parser import _extract_raw_toc, parse_toc_llm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", default="PEPSICO_2022_10K", metavar="DOC_ID")
    parser.add_argument("--pdf-dir", default="data/pdfs")
    args = parser.parse_args()

    pdf_path = Path(args.pdf_dir) / f"{args.doc}.pdf"
    if not pdf_path.exists():
        print(f"Not found: {pdf_path}")
        sys.exit(1)

    llm = LLMClient()
    svc = IngestionLLMService(llm)

    # Step 1: show raw TOC entries
    with fitz.open(pdf_path) as pdf:
        raw = _extract_raw_toc(pdf)

    if raw is None:
        print("No TOC found — would fall back to keyword classifier")
        return

    print(f"\n=== Raw TOC entries ({len(raw)}) ===")
    for name, page in raw:
        print(f"  p.{page:3d}  {name}")

    # Step 2: LLM classification
    print(f"\n=== LLM Classification ===")
    classified = svc.classify_toc(raw)
    if not classified:
        print("LLM classification failed")
        return

    for entry, page, section in classified:
        print(f"  p.{page:3d}  [{section:20s}]  {entry}")

    # Step 3: resulting page map (key pages)
    print(f"\n=== Page→Section map (sample) ===")
    page_map = parse_toc_llm(pdf_path, svc)
    sections_seen: dict[str, list[int]] = {}
    for page, section in sorted(page_map.items()):
        sections_seen.setdefault(section, []).append(page)

    for section, pages in sorted(sections_seen.items()):
        ranges = f"p.{pages[0]}–p.{pages[-1]}" if len(pages) > 1 else f"p.{pages[0]}"
        print(f"  {section:22s}  {len(pages):4d} pages  ({ranges})")


if __name__ == "__main__":
    main()
