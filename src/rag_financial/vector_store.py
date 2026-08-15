"""ChromaDB vector store wrapper with versioned corpus management.

Centralises all ChromaDB interactions. Versioning logic (versions.json) lives
here alongside the store, since it exists solely to manage chunk lifecycle.
"""

import json
import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .llm import LLMClient

logger = logging.getLogger(__name__)

CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "financebench"
VERSIONS_PATH = "data/versions.json"


class VectorStore:
    """Versioned ChromaDB wrapper for access-controlled document retrieval.

    Manages the full chunk lifecycle:
    - add: insert chunks tagged with a version timestamp
    - flip: atomically set the active version pointer (versions.json)
    - search: retrieve chunks filtered by active version + access role
    - gc: delete unreachable chunks (stale versions)
    - delete: remove a document entirely

    Args:
        llm: LLMClient providing the embedding model.
        chroma_path: Directory for ChromaDB persistence.
        collection_name: ChromaDB collection name.
        versions_path: Path to the active-version registry JSON file.
    """

    def __init__(
        self,
        llm: LLMClient,
        chroma_path: str = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
        versions_path: str | None = None,
    ) -> None:
        # versions.json lives next to the chroma directory; derive path from chroma_path
        # so that callers using a non-default chroma_path (e.g. hw-05 pointing at hw-02's
        # data directory) pick up the correct versions file automatically.
        self._versions_path = (
            Path(versions_path) if versions_path is not None
            else Path(chroma_path).parent / "versions.json"
        )
        self._versions_cache: dict[str, str] | None = None
        self._store = Chroma(
            collection_name=collection_name,
            embedding_function=llm.embeddings,
            persist_directory=chroma_path,
        )

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_documents(self, documents: list[Document]) -> None:
        """Insert chunks into the store.

        Args:
            documents: LangChain Documents with metadata including doc_id and version.
        """
        self._store.add_documents(documents)

    def set_active_version(self, doc_id: str, version: str) -> None:
        """Atomically flip the active version pointer for a document.

        After this call, search() returns only chunks with this version.
        Old chunks remain in the store until gc() is called.

        Args:
            doc_id: Document identifier.
            version: New active version timestamp (e.g. '20240115T143022Z').
        """
        self._versions_path.parent.mkdir(parents=True, exist_ok=True)
        versions = self._load_versions()
        versions[doc_id] = version
        tmp = self._versions_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(versions, indent=2))
        tmp.replace(self._versions_path)  # atomic on POSIX
        self._versions_cache = versions
        logger.debug("Active version for %s → %s", doc_id, version)

    def delete(self, doc_id: str) -> None:
        """Remove all chunks for a document and deregister it from versions.json.

        Args:
            doc_id: Document identifier (e.g. 'AAPL_2022_10K').
        """
        collection = self._store._collection
        result = collection.get(where={"doc_id": doc_id})
        if result["ids"]:
            collection.delete(ids=result["ids"])
            logger.info("Deleted %d chunks for %s", len(result["ids"]), doc_id)
        self._remove_version(doc_id)

    def gc(self) -> int:
        """Delete chunks not matching any active version (garbage collection).

        Safe to run at any time — only unreachable chunks are removed.
        Run explicitly via ``scripts/ingest.py --gc`` rather than automatically
        after each ingest, to avoid the TOCTOU race where a concurrent reader
        holds a stale version pointer.

        Returns:
            Number of chunks deleted.
        """
        versions = self._load_versions()
        collection = self._store._collection

        # Paginate to avoid SQLite "too many SQL variables" on large collections.
        stale_ids: list[str] = []
        batch_size = 500
        offset = 0
        while True:
            result = collection.get(include=["metadatas"], limit=batch_size, offset=offset)
            if not result["ids"]:
                break
            for id_, meta in zip(result["ids"], result["metadatas"]):
                if (
                    meta.get("doc_id") not in versions
                    or meta.get("version") != versions[meta["doc_id"]]
                ):
                    stale_ids.append(id_)
            offset += batch_size

        if stale_ids:
            collection.delete(ids=stale_ids)
            logger.info("GC: removed %d stale chunks", len(stale_ids))
        return len(stale_ids)

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        allowed_companies: list[str],
        k: int = 5,
    ) -> list[Document]:
        """Retrieve top-k chunks relevant to query, scoped to allowed companies.

        Filters by active version (from versions.json) and company membership
        at the ChromaDB level — no unauthorized content reaches the caller.

        Args:
            query: User question for similarity search.
            allowed_companies: Companies the caller is authorised to access.
            k: Number of chunks to retrieve.

        Returns:
            List of relevant Documents with metadata.
        """
        allowed_doc_ids = self._filter_doc_ids(allowed_companies)

        if not allowed_doc_ids:
            logger.warning("No accessible documents for companies=%s", allowed_companies)
            return []

        versions = self._load_versions()
        retriever = self._store.as_retriever(
            search_kwargs={
                "k": k,
                "filter": {
                    "$and": [
                        {"doc_id": {"$in": allowed_doc_ids}},
                        {"version": {"$in": [versions[d] for d in allowed_doc_ids]}},
                    ]
                },
            }
        )
        return retriever.invoke(query)

    def as_langchain_retriever(
        self,
        allowed_companies: list[str],
        k: int = 10,
        company: str | None = None,
        year: str | None = None,
        sections: list[str] | None = None,
    ):
        """Return a LangChain retriever scoped to allowed companies and active versions.

        Used by Retriever for the semantic leg of hybrid search.

        Args:
            allowed_companies: Company tokens the caller is authorised to access.
            k: Number of results to retrieve.
            company: Optional company token extracted from the query (pre-filter).
            year: Optional fiscal year extracted from the query (pre-filter).
            sections: Optional list of section types to restrict retrieval to
                (e.g. ["income_statement", "md_a"]). When provided, only chunks
                whose ``section`` metadata field matches are returned.

        Returns:
            A LangChain VectorStoreRetriever with pre-applied metadata filter.
        """
        allowed_doc_ids = self._filter_doc_ids(allowed_companies)
        if not allowed_doc_ids:
            return self._store.as_retriever(search_kwargs={"k": k})

        versions = self._load_versions()
        filter_clauses: list[dict] = [
            {"doc_id": {"$in": allowed_doc_ids}},
            {"version": {"$in": [versions[d] for d in allowed_doc_ids]}},
        ]
        if company and company in allowed_companies:
            filter_clauses.append({"company": {"$eq": company}})
        if year:
            filter_clauses.append({"year": {"$eq": year}})
        if sections:
            filter_clauses.append({"section": {"$in": sections}})

        return self._store.as_retriever(
            search_kwargs={"k": k, "filter": {"$and": filter_clauses}}
        )

    def active_version(self, doc_id: str) -> str | None:
        """Return the active version for a document, or None if not indexed."""
        return self._load_versions().get(doc_id)

    def indexed_docs(self) -> list[str]:
        """Return sorted list of currently indexed doc_ids."""
        return sorted(self._load_versions().keys())

    def get_all_documents(
        self,
        allowed_companies: list[str],
        company: str | None = None,
        year: str | None = None,
    ) -> list[Document]:
        """Return all active chunks accessible to the given companies.

        Used to build an in-memory BM25 index for hybrid search.

        Args:
            allowed_companies: Company tokens the caller is authorised to access.
            company: Optional company token to narrow the result set.
            year: Optional fiscal year to narrow the result set.

        Returns:
            All Documents matching active version + company/year filter.
        """
        allowed_doc_ids = set(self._filter_doc_ids(allowed_companies))
        if not allowed_doc_ids:
            return []

        versions = self._load_versions()
        effective_companies = (
            {company} if company and company in allowed_companies else set(allowed_companies)
        )

        result = self._store._collection.get(include=["documents", "metadatas"])
        docs = []
        for text, meta in zip(result["documents"], result["metadatas"]):
            if (
                meta.get("doc_id") in allowed_doc_ids
                and meta.get("version") == versions.get(meta["doc_id"])
                and meta.get("company") in effective_companies
                and (year is None or meta.get("year") == year)
            ):
                docs.append(Document(page_content=text, metadata=meta))
        return docs

    # ------------------------------------------------------------------
    # Batch metadata operations (for backfill scripts)
    # ------------------------------------------------------------------

    def update_metadata_batch(
        self,
        ids: list[str],
        metadatas: list[dict],
        batch_size: int = 500,
    ) -> None:
        """Update metadata for existing chunks in batches.

        Args:
            ids: Chunk IDs to update.
            metadatas: New metadata dicts corresponding to each id.
            batch_size: Max IDs per ChromaDB update call (avoids payload limits).
        """
        collection = self._store._collection
        for start in range(0, len(ids), batch_size):
            collection.update(
                ids=ids[start : start + batch_size],
                metadatas=metadatas[start : start + batch_size],
            )
            logger.debug("Updated metadata batch %d–%d", start, start + batch_size)

    def query_chunks(
        self,
        where: dict,
        include: list[str] | None = None,
        limit: int | None = None,
    ) -> dict:
        """Raw ChromaDB query scoped by a where clause.

        Intended for diagnostics and backfill scripts. For retrieval use
        ``search()`` or ``as_langchain_retriever()``.

        Args:
            where: ChromaDB where clause (e.g. ``{"doc_id": {"$eq": "..."}}``.
            include: Fields to include (e.g. ``["metadatas", "documents"]``).
            limit: Maximum results to return.

        Returns:
            ChromaDB result dict with requested fields.
        """
        kwargs: dict = {"where": where, "include": include or ["metadatas"]}
        if limit is not None:
            kwargs["limit"] = limit
        return self._store._collection.get(**kwargs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _filter_doc_ids(self, allowed_companies: list[str]) -> list[str]:
        """Return active doc_ids whose company is in allowed_companies."""
        versions = self._load_versions()
        all_meta = self._store._collection.get(include=["metadatas"])
        return list({
            meta["doc_id"]
            for meta in all_meta["metadatas"]
            if meta.get("doc_id") in versions
            and meta.get("company") in allowed_companies
        })

    def _load_versions(self) -> dict[str, str]:
        if self._versions_cache is not None:
            return self._versions_cache
        if self._versions_path.exists():
            with self._versions_path.open() as f:
                loaded: dict[str, str] = json.load(f)
        else:
            loaded = {}
        self._versions_cache = loaded
        return loaded

    def _remove_version(self, doc_id: str) -> None:
        versions = self._load_versions()
        if doc_id in versions:
            del versions[doc_id]
            tmp = self._versions_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(versions, indent=2))
            tmp.replace(self._versions_path)
            self._versions_cache = versions
