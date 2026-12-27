import hashlib
import threading
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import settings
from app.core.logging import get_logger
from app.services.embedding import get_embedding_model

logger = get_logger(__name__)


# Requests run in a thread pool: open the store once, and index one paper at a time.
_open_lock = threading.Lock()
_write_lock = threading.Lock()


class VectorStoreError(Exception):
    pass


def get_vector_store() -> Chroma:
    with _open_lock:
        return _open_vector_store()


@lru_cache(maxsize=1)
def _open_vector_store() -> Chroma:
    logger.info("Opening Chroma collection '%s'", settings.chroma_collection_name)
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=str(settings.chroma_persist_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _chunk_id(index: int, chunk: Document) -> str:
    key = f"{chunk.metadata['source']}\0{index}\0{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()


def add_chunks(chunks: list[Document]) -> None:
    """Index one paper's chunks, replacing any earlier upload with the same filename."""
    if not chunks:
        return

    try:
        store = get_vector_store()
        source = chunks[0].metadata["source"]
        ids = [_chunk_id(i, chunk) for i, chunk in enumerate(chunks)]
        with _write_lock:
            old_ids = store.get(where={"source": source}, include=[])["ids"]
            # Add first, so a failed embedding leaves the earlier version searchable.
            store.add_documents(chunks, ids=ids)
            stale_ids = list(set(old_ids) - set(ids))
            if stale_ids:
                store.delete(ids=stale_ids)
        logger.info("Added %d chunks to vector store", len(chunks))
    except Exception as exc:
        logger.error("Failed to add chunks to vector store: %s", exc)
        raise VectorStoreError("Could not store document embeddings.") from exc


def similarity_search(query: str, top_k: int | None = None) -> list[tuple[Document, float]]:
    k = top_k or settings.retrieval_top_k

    try:
        store = get_vector_store()
      
        results = store.similarity_search_with_relevance_scores(query, k=k)
        logger.info("Retrieved %d chunks for query (top_k=%d)", len(results), k)
        return results
    except Exception as exc:
        logger.error("Similarity search failed: %s", exc)
        raise VectorStoreError("Could not search the document index.") from exc
