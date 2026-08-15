"""LangChain LCEL RAG pipeline.
Input:  {"question": str, "role": str}
Output: ChainResult (RAGResponse + retrieved docs)
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from .llm import LLMClient
from .models import RAGResponse
from .prompts import RAG_PROMPT, SYSTEM_PROMPT
from .retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class ChainResult:
    """Output of RAGChain.run() — answer and the exact docs used to generate it."""
    response: RAGResponse
    docs: list[Document]


class RAGChain:
    """LCEL RAG pipeline for financial document Q&A.

    Args:
        llm: LLMClient providing the chat model.
        retriever: Access-control-aware Retriever.
    """

    _EMPTY_RESPONSE = RAGResponse(
        answer="No relevant documents found for your role and question.",
        sources=[],
        chart_data=None,
    )

    def __init__(self, llm: LLMClient, retriever: Retriever) -> None:
        self._retriever = retriever

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", RAG_PROMPT),
        ])
        self._llm_chain = prompt | llm.chat.with_structured_output(RAGResponse)

    def run(
        self,
        question: str,
        role: str,
        on_step: "Callable[[str], None] | None" = None,
    ) -> ChainResult:
        """Retrieve docs, generate answer, return both.

        Args:
            question: User's natural language question.
            role: Caller's access role for document filtering.
            on_step: Optional callback called with a short status string before
                each major step (retrieval, generation). Useful for CLI progress.

        Returns:
            ChainResult with RAGResponse and the retrieved Document list.
        """
        logger.info("RAG query: role=%s question=%r", role, question[:80])

        if on_step:
            on_step("Searching documents...")
        docs = self._retriever.retrieve(question, role)
        if not docs:
            return ChainResult(response=self._EMPTY_RESPONSE, docs=[])

        if on_step:
            on_step("Generating answer...")
        context = self._format_context(docs)
        response = self._llm_chain.invoke({"question": question, "context": context})
        return ChainResult(response=response, docs=docs)

    @staticmethod
    def _format_context(docs: list[Document]) -> str:
        parts = []
        for doc in docs:
            m = doc.metadata
            header = f"[{m.get('doc_id', '?')} | page {m.get('page', '?')} | {m.get('content_type', 'text')}]"
            # For table chunks: pass original markdown (not topical summary) so LLM has actual figures.
            content = m.get("raw_table") or doc.page_content
            # Sanitize lone surrogate chars that PyMuPDF/fitz produces when PDF bytes
            # are decoded with surrogateescape. Pydantic v2 serializes with ensure_ascii=False,
            # so surrogates reach the JSON encoder and cause UnicodeEncodeError at the API call.
            if isinstance(content, str):
                content = content.encode("utf-8", errors="replace").decode("utf-8")
            parts.append(f"{header}\n{content}")
        return "\n\n---\n\n".join(parts)
