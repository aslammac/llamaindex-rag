"""RAG query engine backed by Qdrant vector store."""
import logging

from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever

from app.config import settings
from app.ingestion import build_index_from_store

logger = logging.getLogger(__name__)


def build_llm():
    """Return the LLM based on the configured provider."""
    if settings.provider == "ollama":
        from llama_index.llms.ollama import Ollama
        return Ollama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            request_timeout=120.0,
        )
    else:
        from llama_index.llms.openai import OpenAI
        return OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
        )


def build_query_engine(collection_name: str | None = None) -> RetrieverQueryEngine:
    """Build a RetrieverQueryEngine from the existing Qdrant index."""
    index: VectorStoreIndex = build_index_from_store(collection_name)

    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=settings.top_k,
    )

    llm = build_llm()

    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=llm,
        streaming=False,
    )

    logger.info(
        "Query engine ready (provider=%s, model=%s, top_k=%d).",
        settings.provider,
        settings.llm_model,
        settings.top_k,
    )
    return query_engine


async def run_query(question: str, collection_name: str | None = None) -> dict:
    """Run a RAG query and return the answer with source info."""
    engine = build_query_engine(collection_name)
    response = engine.query(question)

    sources = []
    print(response)
    for node in response.source_nodes:
        sources.append(
            {
                "score": round(float(node.score or 0), 4),
                "text": node.node.get_content()[:300],
                "metadata": node.node.metadata,
            }
        )

    return {
        "answer": str(response),
        "sources": sources,
    }
