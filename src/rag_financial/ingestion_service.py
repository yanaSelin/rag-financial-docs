"""LLM operations needed only during document ingestion.

Separates ingestion-time domain logic (table summarization, image description,
TOC classification) from the infrastructure client (LLMClient).
"""

import base64
import logging
from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage

from .models import TocClassification
from .prompts import TABLE_SUMMARY_PROMPT, TOC_CLASSIFY_PROMPT, VISION_DESCRIBE_IMAGE

if TYPE_CHECKING:
    from .llm import LLMClient

logger = logging.getLogger(__name__)


class IngestionLLMService:
    """Provides table summarization, image description, and TOC classification.

    Wraps LLMClient to isolate ingestion-time LLM calls from the infrastructure
    client. Use this in Ingestor and toc_parser; use LLMClient directly only
    for retrieval (generate_structured_query) and chain composition.

    Args:
        llm: Initialized LLMClient providing the AzureChatOpenAI instance.
    """

    def __init__(self, llm: "LLMClient") -> None:
        self._chat = llm.chat

    def summarize_table(
        self,
        table_markdown: str,
        page_num: int,
        doc_name: str,
    ) -> str | None:
        """Summarize a financial table as searchable prose using GPT.

        Args:
            table_markdown: Table content in markdown format from PyMuPDF.
            page_num: 1-based page number in the source document.
            doc_name: Document identifier used for prompt context.

        Returns:
            Dense text description with all key figures, or None on failure.
        """
        prompt = TABLE_SUMMARY_PROMPT.format(
            page_num=page_num,
            doc_name=doc_name,
            table_markdown=table_markdown[:2000],
        )
        try:
            response = self._chat.invoke([HumanMessage(content=prompt)])
            summary = str(response.content).strip()
            logger.debug("Table summarized (page %d of %s): %d chars", page_num, doc_name, len(summary))
            return summary or None
        except Exception as exc:
            logger.warning("Table summary failed (page %d of %s): %s", page_num, doc_name, exc)
            return None

    def classify_toc(
        self,
        toc_entries: list[tuple[str, int]],
    ) -> list[tuple[str, int, str]]:
        """Classify a document's TOC entries into section types in a single LLM call.

        Args:
            toc_entries: List of (entry_name, page_number) pairs from the PDF TOC.

        Returns:
            List of (entry_name, page, section_type) triples.
            Returns empty list on failure (caller should fall back to regex).
        """
        toc_text = "\n".join(f"  p.{page:3d}  {name}" for name, page in toc_entries)
        prompt = TOC_CLASSIFY_PROMPT.format(toc_entries=toc_text)
        try:
            structured_llm = self._chat.with_structured_output(TocClassification)
            result = structured_llm.invoke([HumanMessage(content=prompt)])
            classified = [(e.entry, e.page, e.section) for e in result.entries]
            logger.debug(
                "TOC classified: %d entries, sections=%s",
                len(classified),
                sorted({s for _, _, s in classified}),
            )
            return classified
        except Exception as exc:
            logger.warning("TOC classification failed: %s", exc)
            return []

    def describe_image(
        self,
        image_bytes: bytes,
        ext: str,
        page_num: int,
        doc_name: str,
    ) -> str | None:
        """Describe a document image using the Azure OpenAI deployment (multimodal).

        Args:
            image_bytes: Raw image bytes extracted from the PDF.
            ext: Image format extension (e.g. 'png', 'jpeg').
            page_num: 1-based page number in the source document.
            doc_name: Document identifier used for prompt context.

        Returns:
            Text description of the image, or None if the call fails.
        """
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        prompt = VISION_DESCRIBE_IMAGE.format(page_num=page_num, doc_name=doc_name)
        try:
            response = self._chat.invoke(
                [
                    HumanMessage(
                        content=[
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
                        ]
                    )
                ]
            )
            description = str(response.content).strip()
            logger.debug("Image described (page %d of %s): %d chars", page_num, doc_name, len(description))
            return description or None
        except Exception as exc:
            logger.warning("Vision call failed (page %d of %s): %s", page_num, doc_name, exc)
            return None
