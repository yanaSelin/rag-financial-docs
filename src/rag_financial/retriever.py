"""Access-control-aware retriever.

Translates a user role into allowed companies, then delegates to VectorStore.
The access check happens at the vector store level (pre-filter) — no
unauthorized chunks reach the caller.
"""

import logging
from typing import TYPE_CHECKING

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from .access_control import allowed_companies
from .vector_store import VectorStore

if TYPE_CHECKING:
    from .llm import LLMClient

logger = logging.getLogger(__name__)

RRF_K = 60  # dampens the effect of top-ranked results in Reciprocal Rank Fusion


class Retriever:
    """Retrieves document chunks using hybrid search (BM25 + semantic) scoped to role.

    Hybrid search combines:
    - BM25 (keyword): exact financial term matching ("operating margin", "COGS")
    - Semantic (embedding): conceptual similarity via ChromaDB

    Results are fused with Reciprocal Rank Fusion (RRF) via EnsembleRetriever.
    BM25 indexes are built lazily and cached per unique company set to avoid
    rebuilding on every query.

    HyDE is applied to the semantic leg only — BM25 uses the original question
    to preserve exact keyword matching.

    Args:
        store: VectorStore instance shared with the ingestion pipeline.
        llm: LLMClient for HyDE query expansion. If None, queries are used as-is.
        top_k: Number of chunks returned to the caller after fusion.
        bm25_weight: Weight for BM25 leg in RRF fusion (semantic = 1 - bm25_weight).
    """

    def __init__(
        self,
        store: VectorStore,
        llm: "LLMClient | None" = None,
        top_k: int = 10,
        bm25_weight: float = 0.4,
    ) -> None:
        self._store = store
        self._llm = llm
        self._top_k = top_k
        self._bm25_weight = bm25_weight
        self._bm25_cache: dict[tuple, BM25Retriever] = {}

    def _get_bm25(
        self,
        companies: list[str],
        company: str | None = None,
        year: str | None = None,
        sections: list[str] | None = None,
    ) -> BM25Retriever | None:
        """Return a cached BM25Retriever for the given company set and optional filters.

        Loads all active chunks for the companies (optionally narrowed to one
        company/year/section set) and builds a BM25 index. Cached by
        (companies, company, year, sections) — rebuilds only when those change.
        Returns None when no documents match (avoids ZeroDivisionError from empty BM25).
        """
        sections_key = frozenset(sections) if sections else None
        key = (frozenset(companies), company, year, sections_key)
        if key not in self._bm25_cache:
            docs = self._store.get_all_documents(companies, company=company, year=year)
            if sections:
                section_set = set(sections)
                docs = [d for d in docs if d.metadata.get("section") in section_set]
            if not docs:
                logger.debug(
                    "BM25: no docs for companies=%s company=%s year=%s sections=%s — skipping BM25 leg",
                    companies, company, year, sections,
                )
                return None
            bm25 = BM25Retriever.from_documents(docs, k=self._top_k)
            self._bm25_cache[key] = bm25
            logger.debug(
                "BM25 index built: %d docs for companies=%s company=%s year=%s sections=%s",
                len(docs), companies, company, year, sections,
            )
        return self._bm25_cache[key]

    def retrieve(self, question: str, role: str) -> list[Document]:
        """Retrieve relevant chunks using hybrid search, filtered by role.

        Args:
            question: User question for similarity search.
            role: Caller's access role (e.g. 'industrial_analyst', 'admin').

        Returns:
            List of relevant Documents the role is authorised to access.

        Raises:
            PermissionError: If the role has no accessible documents.
        """
        companies = allowed_companies(role)
        if not companies:
            raise PermissionError(f"Unknown role '{role}' — no documents accessible")

        # Extract company, year, HyDE passage, and preferred sections in one LLM call.
        if self._llm is not None:
            sq = self._llm.generate_structured_query(question)
            query_company = sq.company
            if query_company and query_company not in companies:
                logger.debug("Company %s not accessible for role=%s", query_company, role)
                return []
            query_year = sq.year
            semantic_query = sq.hypothetical_passage
            preferred_sections = sq.sections
        else:
            query_company = None
            query_year = None
            semantic_query = question
            preferred_sections = []

        logger.debug("Section routing for %r: %s", question[:60], preferred_sections)

        semantic_retriever = self._store.as_langchain_retriever(
            allowed_companies=companies,
            k=self._top_k,
            company=query_company,
            year=query_year,
            sections=preferred_sections if preferred_sections else None,
        )
        bm25_retriever = self._get_bm25(
            companies,
            company=query_company,
            year=query_year,
            sections=preferred_sections if preferred_sections else None,
        )

        # Run each leg independently: BM25 on original question (exact terms),
        # semantic on HyDE query (conceptual match). Merge via RRF.
        bm25_docs = bm25_retriever.invoke(question) if bm25_retriever is not None else []
        semantic_docs = semantic_retriever.invoke(semantic_query)
        docs = self._rrf_merge(bm25_docs, semantic_docs, preferred_sections)

        # Fallback: if section filtering left too few results, retry without filter.
        if len(docs) < max(2, self._top_k // 2) and preferred_sections:
            logger.info("Section-filtered search returned %d chunks — retrying without filter", len(docs))
            semantic_retriever_fallback = self._store.as_langchain_retriever(
                allowed_companies=companies,
                k=self._top_k,
                company=query_company,
                year=query_year,
            )
            semantic_docs_fallback = semantic_retriever_fallback.invoke(semantic_query)
            docs = self._rrf_merge(bm25_docs, semantic_docs_fallback, preferred_sections)

        if not docs:
            logger.warning("No chunks retrieved for role=%s question=%r", role, question[:80])

        logger.info("Retrieved %d chunks for role=%s", len(docs), role)
        return docs

    # Table boost: applied to table chunks when the question targets financial statement sections.
    # Only fires for income_statement / balance_sheet / cash_flow / equity_statement — sections
    # where precise numbers live in tables, not in narrative prose.
    _TABLE_BOOST = 1.2
    _STATEMENT_SECTIONS = frozenset({"income_statement", "balance_sheet", "cash_flow", "equity_statement"})

    def _rrf_merge(
        self,
        bm25_docs: list[Document],
        semantic_docs: list[Document],
        preferred_sections: list[str] | None = None,
    ) -> list[Document]:
        """Merge two ranked lists using Reciprocal Rank Fusion with optional table boost.

        RRF score = Σ weight_i / (rank_i + 60).
        Table boost (_TABLE_BOOST) is applied when the query targets financial statement
        sections — promotes table chunks over prose within the same section.
        The constant 60 dampens the effect of top ranks.
        """
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(bm25_docs):
            key = doc.page_content[:200]
            scores[key] = scores.get(key, 0) + self._bm25_weight / (rank + RRF_K)
            doc_map[key] = doc

        for rank, doc in enumerate(semantic_docs):
            key = doc.page_content[:200]
            scores[key] = scores.get(key, 0) + (1 - self._bm25_weight) / (rank + RRF_K)
            doc_map[key] = doc

        section_set = set(preferred_sections) if preferred_sections else set()
        if section_set & self._STATEMENT_SECTIONS:
            for key, doc in doc_map.items():
                meta = doc.metadata
                if meta.get("content_type") == "table" and meta.get("section") in self._STATEMENT_SECTIONS:
                    scores[key] *= self._TABLE_BOOST

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[key] for key, _ in ranked[: self._top_k]]
