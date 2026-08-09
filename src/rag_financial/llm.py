"""Infrastructure LLM client — Azure OpenAI connection and retrieval operations.

Exposes:
- ``chat``: AzureChatOpenAI instance for LCEL chain composition
- ``embeddings``: AzureOpenAIEmbeddings for VectorStore initialisation
- ``generate_structured_query()``: HyDE query expansion used by Retriever

Ingestion-time operations (table summary, image description, TOC classification)
live in IngestionLLMService to keep this module focused on infrastructure.
"""

import logging
import os

from langchain_core.messages import HumanMessage
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from .domain import AVAILABLE_YEARS, COMPANIES
from .models import StructuredQuery
from .prompts import STRUCTURED_QUERY_PROMPT

logger = logging.getLogger(__name__)

_EMBEDDING_CHUNK_SIZE = 100
_COMPANY_TOKENS = ", ".join(COMPANIES.keys())
_YEAR_RANGE = " and ".join(f"FY{y}" for y in AVAILABLE_YEARS)


class LLMClient:
    """Wraps AzureChatOpenAI and AzureOpenAIEmbeddings behind a clean interface.

    Instantiate once and pass to VectorStore, Retriever, RAGChain, and
    IngestionLLMService — no other module needs to import LangChain types
    or construct API calls.

    All credentials are read from environment variables at construction time.
    """

    def __init__(
        self,
        chat: AzureChatOpenAI | None = None,
        embedding_deployment: str | None = None,
    ) -> None:
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")

        self._chat = chat or AzureChatOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            api_version=api_version,
            temperature=0,
        )
        self._embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_deployment=embedding_deployment or os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"],
            api_version=api_version,
            chunk_size=_EMBEDDING_CHUNK_SIZE,
        )

    @property
    def chat(self) -> AzureChatOpenAI:
        """Chat model for LCEL chain composition (prompt | llm.chat | ...)."""
        return self._chat

    @property
    def embeddings(self) -> AzureOpenAIEmbeddings:
        """Embedding model for use with vector store initialisation."""
        return self._embeddings

    def generate_structured_query(self, question: str) -> StructuredQuery:
        """Parse a question into a structured retrieval query.

        Extracts company token and fiscal year for ChromaDB pre-filtering,
        and generates a hypothetical 10-K passage for semantic (HyDE) search.
        All three fields are produced in a single LLM call with structured output.

        Args:
            question: User's natural language question.

        Returns:
            StructuredQuery with company, year, and hypothetical_passage.
            On failure, returns a fallback with null filters and the raw question
            as the passage.
        """
        prompt = STRUCTURED_QUERY_PROMPT.format(
            question=question,
            company_tokens=_COMPANY_TOKENS,
            year_range=_YEAR_RANGE,
        )
        try:
            structured_llm = self._chat.with_structured_output(StructuredQuery)
            result = structured_llm.invoke([HumanMessage(content=prompt)])
            logger.debug(
                "Structured query: company=%s year=%s passage=%d chars",
                result.company, result.year, len(result.hypothetical_passage),
            )
            return result
        except Exception as exc:
            logger.warning("Structured query failed, using raw question: %s", exc)
            return StructuredQuery(company=None, year=None, hypothetical_passage=question)
