"""Qdrant vector store initialisation.

Sets up the QdrantClient and QdrantVectorStore used across the application.
Creates the collection on first run if it does not already exist.
"""
import logging

from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.config import settings

logger = logging.getLogger(__name__)

# Embedding dimension for text-embedding-3-small is 1536.
# Adjust if you switch to a different model.
_EMBED_DIM_MAP: dict[str, int] = {
    # OpenAI
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    # Ollama
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
    "bge-m3": 1024,
}


def get_qdrant_client() -> QdrantClient:
    """Return a connected QdrantClient."""
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def get_vector_store(
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> QdrantVectorStore:
    """Return a QdrantVectorStore, creating the collection if needed."""
    if client is None:
        client = get_qdrant_client()
    collection_name = collection_name or settings.qdrant_collection

    _ensure_collection(client, collection_name)

    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
    )


def _ensure_collection(client: QdrantClient, collection_name: str) -> None:
    """Create the Qdrant collection if it doesn't already exist."""
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        dim = _EMBED_DIM_MAP.get(settings.embed_model, 1536)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        logger.info("Created Qdrant collection '%s' (dim=%d)", collection_name, dim)
    else:
        logger.debug("Qdrant collection '%s' already exists.", collection_name)


def delete_collection(
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> None:
    """Delete and recreate the collection (wipe all documents)."""
    if client is None:
        client = get_qdrant_client()
    collection_name = collection_name or settings.qdrant_collection

    client.delete_collection(collection_name)
    logger.info("Deleted Qdrant collection '%s'.", collection_name)
    _ensure_collection(client, collection_name)


def list_collections(client: QdrantClient | None = None) -> list[str]:
    """Return names of all existing Qdrant collections."""
    if client is None:
        client = get_qdrant_client()
    return [c.name for c in client.get_collections().collections]
