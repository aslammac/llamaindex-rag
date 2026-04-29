"""DuckDuckGo web search helper for the RAG pipeline."""
import asyncio
import logging
from typing import Optional

logger = logging.getLogger(__name__)


async def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search DuckDuckGo and return a list of {title, url, snippet} dicts."""
    try:
        from duckduckgo_search import DDGS
    except ImportError as exc:
        raise RuntimeError(
            "duckduckgo-search is not installed. Run: pip install duckduckgo-search"
        ) from exc

    def _sync_search():
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))

    # Run blocking DDGS call in a thread pool so we don't block the event loop
    results = await asyncio.get_event_loop().run_in_executor(None, _sync_search)

    normalised = []
    for r in results:
        normalised.append(
            {
                "title":   r.get("title", ""),
                "url":     r.get("href", r.get("url", "")),
                "snippet": r.get("body", r.get("snippet", "")),
            }
        )
    logger.info("DuckDuckGo returned %d results for: %s", len(normalised), query)
    return normalised


def _format_web_context(results: list[dict]) -> str:
    """Turn DDG results into a plain-text context block for the LLM."""
    lines = ["The following web search results are provided as context:\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}")
        lines.append(f"    URL: {r['url']}")
        lines.append(f"    {r['snippet']}\n")
    return "\n".join(lines)


async def answer_with_web(query: str, results: list[dict], llm) -> str:
    """Ask the LLM to synthesise an answer from DDG search snippets."""
    if not results:
        return "No web search results were found for your query."

    context = _format_web_context(results)
    prompt = (
        f"{context}\n"
        f"Based ONLY on the search results above, answer the following question concisely. "
        f"Cite source numbers like [1] or [2] when referencing a result.\n\n"
        f"Question: {query}"
    )

    # LlamaIndex LLMs expose a synchronous .complete() method
    def _sync_call():
        return str(llm.complete(prompt))

    answer = await asyncio.get_event_loop().run_in_executor(None, _sync_call)
    return answer
