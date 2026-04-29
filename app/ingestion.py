"""Document ingestion pipeline.

Accepts file paths, parses them with LlamaIndex readers, splits into nodes,
embeds and upserts into Qdrant.
"""
import hashlib
import logging
import tempfile
from pathlib import Path
from functools import lru_cache

import redis

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.readers.file import DocxReader, PandasExcelReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext

from app.config import settings
from app.qdrant_store import get_qdrant_client, get_vector_store

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def _get_redis() -> redis.Redis:
    """Lazy singleton Redis client."""
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    client.ping()  # fail fast if Redis is unreachable
    logger.info("Redis connected: %s", settings.redis_url)
    return client


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _dedup_nodes(nodes: list, collection_name: str) -> tuple[list, int]:
    """Return (unique_nodes, skipped_count) using a per-collection Redis SET."""
    r = _get_redis()
    redis_key = f"rag:chunk_hashes:{collection_name}"
    unique, skipped = [], 0
    for node in nodes:
        h = _hash_text(node.get_content())
        # SADD returns 1 if the element was new, 0 if it already existed
        if r.sadd(redis_key, h) == 0:
            skipped += 1
        else:
            unique.append(node)
    return unique, skipped


def build_embed_model():
    """Return the embedding model based on the configured provider."""
    if settings.provider == "ollama":
        from llama_index.embeddings.ollama import OllamaEmbedding
        return OllamaEmbedding(
            model_name=settings.embed_model,
            base_url=settings.ollama_base_url,
        )
    else:
        from llama_index.embeddings.openai import OpenAIEmbedding
        return OpenAIEmbedding(
            model=settings.embed_model,
            api_key=settings.openai_api_key,
        )


async def ingest_files(
    file_contents: list[tuple[str, bytes]],
    collection_name: str | None = None,
) -> dict:
    """
    Ingest a list of (filename, bytes) tuples into Qdrant.

    Returns a dict with stats about the ingestion.
    """
    collection_name = collection_name or settings.qdrant_collection
    embed_model = build_embed_model()

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Write uploaded bytes to temp files so SimpleDirectoryReader can read them
        saved_paths: list[str] = []
        for filename, content in file_contents:
            dest = Path(tmp_dir) / filename
            dest.write_bytes(content)
            saved_paths.append(str(dest))
            logger.info("Saved temp file: %s (%d bytes)", filename, len(content))

        # Load documents
        docs = SimpleDirectoryReader(
            input_files=saved_paths,
            file_extractor={
                ".docx": DocxReader(),
                ".xlsx": PandasExcelReader(),
                ".xls": PandasExcelReader(),
            },
        ).load_data()
        logger.info("Loaded %d document(s) from uploads.", len(docs))

        client = get_qdrant_client()
        vector_store = get_vector_store(client, collection_name)

        # Step 1: chunk only (no embedding yet)
        chunk_pipeline = IngestionPipeline(
            transformations=[SentenceSplitter(chunk_size=512, chunk_overlap=64)],
        )
        all_nodes = chunk_pipeline.run(documents=docs, show_progress=False)
        logger.info("Chunked into %d node(s).", len(all_nodes))

        # Step 2: deduplicate by SHA-256 hash of chunk text (scoped per collection)
        unique_nodes, skipped = _dedup_nodes(all_nodes, collection_name)
        logger.info("Dedup: %d unique, %d skipped (already seen).", len(unique_nodes), skipped)

        # Step 3: embed + store only unique nodes
        nodes_indexed = 0
        if unique_nodes:
            embed_pipeline = IngestionPipeline(
                transformations=[embed_model],
                vector_store=vector_store,
            )
            stored = embed_pipeline.run(nodes=unique_nodes, show_progress=False)
            nodes_indexed = len(stored)

        logger.info("Indexed %d new node(s) into Qdrant.", nodes_indexed)

        return {
            "files_processed": len(file_contents),
            "documents_loaded": len(docs),
            "nodes_indexed": nodes_indexed,
            "nodes_skipped": skipped,
        }


def build_index_from_store(collection_name: str | None = None) -> VectorStoreIndex:
    """Load an existing VectorStoreIndex from Qdrant (no re-embedding)."""
    embed_model = build_embed_model()
    client = get_qdrant_client()
    vector_store = get_vector_store(client, collection_name)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )
