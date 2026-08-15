"""PDF ingestion pipeline: parse → chunk → upsert via VectorStore.

Responsible only for PDF parsing and chunking. All ChromaDB interactions
and versioning are delegated to VectorStore; all LLM calls to IngestionLLMService.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .domain import COMPANIES, CompanyMeta
from .ingestion_service import IngestionLLMService
from .toc_parser import SECTION_OTHER, parse_toc_llm
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
MIN_IMAGE_BYTES = 5_000   # images smaller than this are logos/decorative — skip Vision call
MIN_TABLE_CELLS = 6       # tables smaller than this are layout artifacts — skip summarization


def _parse_doc_id(doc_id: str) -> tuple[str, str, str]:
    """Extract (company, year, doc_type) from a doc_id like 'AAPL_2022_10K'.

    Args:
        doc_id: Document identifier matching the PDF filename without extension.

    Returns:
        Tuple of (company, year, doc_type).

    Raises:
        ValueError: If doc_id format is unrecognised.
    """
    parts = doc_id.split("_")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse doc_id '{doc_id}': expected at least 3 parts")
    return "_".join(parts[:-2]), parts[-2], parts[-1]


class Ingestor:
    """Parses PDFs into chunks and indexes them via VectorStore.

    Single responsibility: PDF → Documents. Storage and versioning
    are handled by VectorStore; all LLM calls by IngestionLLMService.

    Args:
        svc: IngestionLLMService for Vision image description and table summarization.
        store: VectorStore for chunk persistence and version management.
    """

    def __init__(self, svc: IngestionLLMService, store: VectorStore) -> None:
        self._svc = svc
        self._store = store
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )

    def ingest(self, pdf_path: Path) -> int:
        """Parse a PDF and index all chunks via VectorStore.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Number of chunks indexed.
        """
        doc_id = pdf_path.stem
        company, year, doc_type = _parse_doc_id(doc_id)
        meta = COMPANIES.get(company, CompanyMeta(sector="Unknown", role="admin"))
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        logger.info("Ingesting %s (company=%s, year=%s, version=%s)", doc_id, company, year, version)

        page_sections = parse_toc_llm(pdf_path, self._svc)
        logger.info("TOC classified %d pages for %s", len(page_sections), doc_id)

        documents: list[Document] = []

        with fitz.open(pdf_path) as pdf:
            for page_index in range(len(pdf)):
                page_num = page_index + 1
                page = pdf[page_index]

                base_metadata = {
                    "doc_id": doc_id,
                    "version": version,
                    "company": company,
                    "year": year,
                    "doc_type": doc_type,
                    "sector": meta.sector,
                    "role": meta.role,
                    "page": page_num,
                    "section": page_sections.get(page_num, SECTION_OTHER),
                }

                documents.extend(
                    self._extract_page_chunks(pdf, page, page_num, base_metadata, doc_id)
                )

        if documents:
            self._store.add_documents(documents)
            logger.info("Indexed %d chunks for %s@%s", len(documents), doc_id, version)
            self._store.set_active_version(doc_id, version)

        return len(documents)

    def _extract_page_chunks(
        self,
        pdf: fitz.Document,
        page: fitz.Page,
        page_num: int,
        base_metadata: dict,
        doc_id: str,
    ) -> list[Document]:
        """Extract all chunk types from a single page."""
        chunks: list[Document] = []
        chunks.extend(self._extract_text_chunks(page, base_metadata))
        chunks.extend(self._extract_image_chunks(pdf, page, page_num, base_metadata, doc_id))
        chunks.extend(self._extract_table_chunks(page, page_num, base_metadata, doc_id))
        return chunks

    def _extract_text_chunks(
        self,
        page: fitz.Page,
        base_metadata: dict,
    ) -> list[Document]:
        """Split page text into overlapping chunks."""
        text = page.get_text()
        if not text.strip():
            return []
        return [
            Document(page_content=chunk, metadata={**base_metadata, "content_type": "text"})
            for chunk in self._splitter.split_text(text)
        ]

    def _extract_image_chunks(
        self,
        pdf: fitz.Document,
        page: fitz.Page,
        page_num: int,
        base_metadata: dict,
        doc_id: str,
    ) -> list[Document]:
        """Describe each image on the page via Vision and return as chunks."""
        chunks: list[Document] = []
        for img_index, img_info in enumerate(page.get_images(full=True)):
            description = self._describe_image(pdf, img_info, page_num, doc_id)
            if description:
                chunks.append(Document(
                    page_content=description,
                    metadata={**base_metadata, "content_type": "image", "image_index": img_index},
                ))
        return chunks

    def _extract_table_chunks(
        self,
        page: fitz.Page,
        page_num: int,
        base_metadata: dict,
        doc_id: str,
    ) -> list[Document]:
        """Summarize each table on the page and return as chunks."""
        chunks: list[Document] = []
        for tbl_index, table in enumerate(page.find_tables().tables):
            if table.row_count * table.col_count < MIN_TABLE_CELLS:
                continue
            try:
                markdown = table.to_markdown()
            except Exception as exc:
                logger.debug("Table markdown failed (page %d of %s): %s", page_num, doc_id, exc)
                continue
            summary = self._svc.summarize_table(markdown, page_num, doc_id)
            if summary:
                try:
                    raw_markdown = table.to_markdown()[:3000]
                except Exception:
                    raw_markdown = ""
                chunks.append(Document(
                    page_content=summary,
                    metadata={
                        **base_metadata,
                        "content_type": "table",
                        "table_index": tbl_index,
                        "raw_table": raw_markdown,
                    },
                ))
        return chunks

    def _describe_image(
        self,
        pdf: fitz.Document,
        img_info: tuple,
        page_num: int,
        doc_id: str,
    ) -> str | None:
        """Extract image bytes from PDF and call Vision service."""
        xref = img_info[0]  # first element of PyMuPDF image tuple is the xref
        try:
            base_image = pdf.extract_image(xref)
            image_bytes = base_image["image"]
        except Exception as exc:
            logger.debug("Could not extract image xref=%d from %s: %s", xref, doc_id, exc)
            return None

        if len(image_bytes) < MIN_IMAGE_BYTES:
            return None

        return self._svc.describe_image(image_bytes, base_image.get("ext", "png"), page_num, doc_id)
