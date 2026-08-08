"""Financial Document Analyst — interactive Q&A entry point."""

import logging
import os
import warnings

from dotenv import load_dotenv

from rag_financial.access_control import valid_roles
from rag_financial.chain import RAGChain
from rag_financial.llm import LLMClient
from rag_financial.retriever import Retriever
from rag_financial.vector_store import VectorStore
from rag_financial.visualizer import render_chart

load_dotenv()
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
warnings.filterwarnings("ignore", message="Core Pydantic V1 functionality")


def _validate_env() -> None:
    for key in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY",
                "AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"):
        if not os.environ.get(key):
            raise RuntimeError(f"Missing required environment variable: {key}")


def _step(msg: str) -> None:
    print(f"  {msg}", flush=True)


def main() -> None:
    """Run the interactive financial document Q&A loop."""
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        filename="logs/app.log",
        filemode="a",
    )
    _validate_env()

    llm = LLMClient()
    store = VectorStore(llm=llm)
    retriever = Retriever(store=store, llm=llm)
    chain = RAGChain(llm=llm, retriever=retriever)

    indexed = store.indexed_docs()
    if not indexed:
        print("No documents indexed. Run: python scripts/ingest.py")
        return

    print(f"Indexed documents: {', '.join(indexed)}")
    print(f"Available roles:   {', '.join(valid_roles())}")
    print("Type 'quit' to exit.\n")

    while True:
        role = input("Role: ").strip()
        if role.lower() == "quit":
            break

        question = input("Question: ").strip()
        if question.lower() == "quit":
            break
        if not question:
            continue

        try:
            result = chain.run(question=question, role=role, on_step=_step)
        except PermissionError as exc:
            print(f"Access denied: {exc}\n")
            continue

        response = result.response
        print(f"\nAnswer: {response.answer}")

        if response.sources:
            print("\nSources:")
            for src in response.sources:
                print(f"  {src.doc_name} — page {src.page} [{src.content_type}]")

        if response.chart_data:
            chart_path = render_chart(response.chart_data)
            print(f"\nChart saved: {chart_path}")

        print()


if __name__ == "__main__":
    main()
