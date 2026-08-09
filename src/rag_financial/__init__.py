"""Public API for the rag_financial installable package.

External consumers (e.g. hw-05) should import only from here:

    from rag_financial import index_documents, create_rag_tool

The LLM is injected by the caller so hw-05 can share a single AzureChatOpenAI
instance across all tools. Embeddings are always built from env vars (separate
deployment).
"""

from pathlib import Path

from langchain_core.tools import BaseTool, tool
from langchain_openai import AzureChatOpenAI

from .chain import RAGChain
from .ingestion_service import IngestionLLMService
from .ingestor import Ingestor
from .llm import LLMClient
from .retriever import Retriever
from .vector_store import VectorStore


def index_documents(
    llm: AzureChatOpenAI,
    pdf_dir: Path,
    chroma_path: str = "data/chroma",
) -> int:
    """Index all PDFs in pdf_dir into a ChromaDB collection.

    Args:
        llm: AzureChatOpenAI instance for ingestion-time LLM calls (Vision,
            table summarization, TOC classification).
        pdf_dir: Directory containing PDF files to index.
        chroma_path: Path to the ChromaDB persistence directory.

    Returns:
        Total number of chunks indexed across all PDFs.
    """
    llm_client = LLMClient(chat=llm)
    store = VectorStore(llm=llm_client, chroma_path=chroma_path)
    svc = IngestionLLMService(llm=llm_client)
    ingestor = Ingestor(svc=svc, store=store)

    total = 0
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        total += ingestor.ingest(pdf)
    return total


def create_rag_tool(
    llm: AzureChatOpenAI,
    chroma_path: str = "data/chroma",
    role: str = "admin",
    embedding_deployment: str | None = None,
) -> BaseTool:
    """Return a LangChain @tool that answers questions from indexed financial documents.

    The returned tool is ready to be passed into a LangGraph agent's tool list.

    Args:
        llm: AzureChatOpenAI instance for RAG chain generation (chat deployment).
        chroma_path: Path to the ChromaDB persistence directory (must be
            pre-populated via index_documents or the ingest script).
        role: Access control role for document filtering. Use "admin" for
            unrestricted access. See rag_financial.domain.ROLE_COMPANIES
            for available roles.
        embedding_deployment: Azure deployment name for embeddings. If None,
            falls back to AZURE_OPENAI_EMBEDDING_DEPLOYMENT env var.

    Returns:
        A LangChain tool callable with signature (question: str) -> str.
    """
    llm_client = LLMClient(chat=llm, embedding_deployment=embedding_deployment)
    store = VectorStore(llm=llm_client, chroma_path=chroma_path)
    retriever = Retriever(store=store, llm=llm_client)
    chain = RAGChain(llm=llm_client, retriever=retriever)

    @tool
    def search_financial_documents(question: str) -> str:
        """Search indexed annual reports for company financial information.

        Covers 10-K filings for 3M, Coca-Cola, PepsiCo, Verizon, and Corning
        for fiscal years 2021 and 2022 only. Do NOT use for other companies,
        other years, or real-time financial data.
        """
        result = chain.run(question=question, role=role)
        return result.response.answer

    return search_financial_documents


__all__ = ["index_documents", "create_rag_tool"]
