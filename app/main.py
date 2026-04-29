"""FastAPI application — LlamaIndex RAG with Qdrant.

Endpoints
---------
GET  /health         → service liveness check
POST /ingest         → upload files and index them
POST /query          → query the RAG pipeline
DELETE /collection   → wipe the vector store and recreate collection
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import List, Optional
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import settings
from app.ingestion import ingest_files
from app.qdrant_store import _ensure_collection, delete_collection, get_qdrant_client, list_collections
from app.query_engine import run_query, build_llm
from app.web_search import web_search, answer_with_web
from app.sessions import (
    create_session, get_session, list_sessions, delete_session,
    append_message, get_messages, update_session_title, export_session_markdown,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Startup / Shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — verifying Qdrant connection …")
    try:
        client = get_qdrant_client()
        client.get_collections()
        logger.info("Qdrant connection OK.")
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not reach Qdrant: %s", exc)
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="LlamaIndex RAG API",
    description="RAG pipeline powered by LlamaIndex, FastAPI, and Qdrant.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/ui", include_in_schema=False)
async def chat_ui():
    """Serve the built-in chat interface."""
    return FileResponse("app/static/index.html")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    collection: Optional[str] = None
    mode: str = "rag"  # "rag" | "web" | "rag+web"
    session_id: Optional[str] = None  # attach query to a chat session


class SearchSource(BaseModel):
    title: str = ""
    url: str = ""
    snippet: str = ""
    # RAG fields (optional)
    file_name: str = ""
    score: float = 0.0
    source_type: str = "rag"  # "rag" | "web"


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class IngestResponse(BaseModel):
    message: str
    files_processed: int
    documents_loaded: int
    nodes_indexed: int
    nodes_skipped: int = 0


class HealthResponse(BaseModel):
    status: str
    qdrant_collection: str
    llm_model: str
    embed_model: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Liveness check — also returns current configuration."""
    return HealthResponse(
        status="ok",
        qdrant_collection=settings.qdrant_collection,
        llm_model=settings.llm_model,
        embed_model=settings.embed_model,
    )


@app.post(
    "/ingest",
    response_model=IngestResponse,
    tags=["RAG"],
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "files": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                            },
                            "collection": {
                                "type": "string",
                                "description": "Optional Qdrant collection name to index the files into.",
                            }
                        },
                        "required": ["files"],
                    }
                }
            },
            "required": True,
        }
    },
)
async def ingest(
    files: List[UploadFile] = File(...),
    collection: Optional[str] = Form(default=None),
):
    """
    Upload one or more documents (PDF, TXT, DOCX, etc.) and index them in Qdrant.

    - Accepts multipart/form-data with field name `files`.
    - Returns the number of nodes indexed.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    file_contents: list[tuple[str, bytes]] = []
    for upload in files:
        content = await upload.read()
        if not content:
            raise HTTPException(
                status_code=400,
                detail=f"File '{upload.filename}' is empty.",
            )
        file_contents.append((upload.filename or "upload.bin", content))

    try:
        stats = await ingest_files(file_contents, collection_name=collection)
    except Exception as exc:
        logger.exception("Ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        message="Documents ingested successfully.",
        **stats,
    )


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(request: QueryRequest):
    """
    Query the RAG pipeline.

    - Retrieves the top-k most relevant chunks from Qdrant.
    - Passes them as context to the LLM and returns the generated answer.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        result = await run_query(request.query, collection_name=request.collection)
    except Exception as exc:
        logger.exception("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return QueryResponse(**result)


@app.post("/search", tags=["RAG"])
async def unified_search(request: QueryRequest):
    """
    Unified search endpoint supporting three modes:
    - "rag"     : query only the local Qdrant vector store
    - "web"     : fetch DuckDuckGo results and synthesise with LLM
    - "rag+web" : run both in parallel and merge context for one LLM call

    Optionally pass session_id to persist messages to chat history.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    mode = (request.mode or "rag").lower()
    if mode not in ("rag", "web", "rag+web"):
        raise HTTPException(status_code=400, detail="mode must be 'rag', 'web', or 'rag+web'")

    try:
        if mode == "rag":
            result = await run_query(request.query, collection_name=request.collection)
            response = {
                "answer": result["answer"],
                "mode": "rag",
                "rag_sources": result["sources"],
                "web_sources": [],
            }

        elif mode == "web":
            web_results = await web_search(request.query)
            llm = build_llm()
            answer = await answer_with_web(request.query, web_results, llm)
            response = {
                "answer": answer,
                "mode": "web",
                "rag_sources": [],
                "web_sources": web_results,
            }

        else:  # rag+web
            import asyncio as _asyncio
            rag_task = _asyncio.create_task(
                run_query(request.query, collection_name=request.collection)
            )
            web_task = _asyncio.create_task(web_search(request.query))
            rag_result, web_results = await _asyncio.gather(rag_task, web_task)

            from app.web_search import _format_web_context
            rag_context = rag_result["answer"]
            web_context = _format_web_context(web_results)
            llm = build_llm()

            combined_prompt = (
                f"Local knowledge base answer:\n{rag_context}\n\n"
                f"{web_context}\n"
                f"Combine both sources and give a comprehensive answer. "
                f"Cite web sources with [N] notation.\n"
                f"Question: {request.query}"
            )

            def _sync_call():
                return str(llm.complete(combined_prompt))

            import asyncio as _asyncio2
            final_answer = await _asyncio2.get_event_loop().run_in_executor(None, _sync_call)

            response = {
                "answer": final_answer,
                "mode": "rag+web",
                "rag_sources": rag_result["sources"],
                "web_sources": web_results,
            }

        # ── Persist to session history ─────────────────────────────────────
        if request.session_id:
            sid = request.session_id
            if get_session(sid):  # only save if session exists
                append_message(sid, "user", request.query, mode=mode)
                append_message(
                    sid, "assistant", response["answer"],
                    mode=mode,
                    rag_sources=response["rag_sources"],
                    web_sources=response["web_sources"],
                )
                # Auto-name session from 1st message (message_count was 0 before)
                session = get_session(sid)
                if session and session.get("message_count", 0) <= 2:
                    title = request.query[:60] + ("…" if len(request.query) > 60 else "")
                    update_session_title(sid, title)

        return response

    except Exception as exc:
        logger.exception("Unified search failed (mode=%s): %s", mode, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Session / Chat history endpoints
# ---------------------------------------------------------------------------

@app.get("/sessions", tags=["Sessions"])
async def list_chat_sessions(limit: int = 50):
    """List the most recent chat sessions (newest first)."""
    try:
        sessions = list_sessions(limit=limit)
    except Exception as exc:
        logger.exception("Failed to list sessions: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"sessions": sessions}


@app.post("/sessions", tags=["Sessions"], status_code=201)
async def create_chat_session(title: str = "New Chat"):
    """Create a new empty chat session and return its metadata."""
    try:
        session = create_session(title=title)
    except Exception as exc:
        logger.exception("Failed to create session: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return session


@app.get("/sessions/{session_id}", tags=["Sessions"])
async def get_chat_session(session_id: str):
    """Return metadata + full message history for a session."""
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    messages = get_messages(session_id)
    return {**session, "messages": messages}


@app.delete("/sessions/{session_id}", tags=["Sessions"])
async def delete_chat_session(session_id: str):
    """Permanently delete a session and all its messages."""
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": f"Session {session_id} deleted."}


@app.get("/sessions/{session_id}/export", tags=["Sessions"])
async def export_chat_session(session_id: str):
    """Export a session as a Markdown file download."""
    from fastapi.responses import Response
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    md = export_session_markdown(session_id)
    filename = session["title"][:40].replace(" ", "_").replace("/", "-") + ".md"
    return Response(
        content=md,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.delete("/collection", tags=["System"])
async def wipe_collection():
    """Delete and recreate the default Qdrant collection (removes all indexed documents)."""
    try:
        delete_collection()
    except Exception as exc:
        logger.exception("Failed to delete collection: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"message": f"Collection '{settings.qdrant_collection}' wiped and recreated."}


# ---------------------------------------------------------------------------
# Multi-collection endpoints
# ---------------------------------------------------------------------------

@app.get("/collections", tags=["Collections"])
async def get_collections():
    """List the names of all existing Qdrant collections."""
    try:
        names = list_collections()
    except Exception as exc:
        logger.exception("Failed to list collections: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"collections": names}


@app.post("/collections/{collection_name}", tags=["Collections"], status_code=201)
async def create_collection(collection_name: str):
    """
    Create a named empty collection.

    Idempotent — safe to call even if the collection already exists.
    """
    try:
        client = get_qdrant_client()
        _ensure_collection(client, collection_name)
    except Exception as exc:
        logger.exception("Failed to create collection '%s': %s", collection_name, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"message": f"Collection '{collection_name}' is ready."}


@app.delete("/collections/{collection_name}", tags=["Collections"])
async def wipe_named_collection(collection_name: str):
    """Delete and recreate a named Qdrant collection (removes all its documents)."""
    try:
        delete_collection(collection_name=collection_name)
    except Exception as exc:
        logger.exception("Failed to delete collection '%s': %s", collection_name, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"message": f"Collection '{collection_name}' wiped and recreated."}


# ---------------------------------------------------------------------------
# OpenAI-compatible endpoints (for Open WebUI integration)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str          # "system" | "user" | "assistant"
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "rag-model"
    messages: List[ChatMessage]
    collection: Optional[str] = None   # custom field — which Qdrant collection to query


@app.get("/v1/models", tags=["OpenAI Compatible"])
async def list_models():
    """Return available models in OpenAI format — required by Open WebUI on connection."""
    collections = list_collections()
    # Expose each collection as a separate "model" so users can pick one in Open WebUI
    models = [
        {
            "id": name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "llamaindex-rag",
        }
        for name in (collections or [settings.qdrant_collection])
    ]
    return {"object": "list", "data": models}


@app.post("/v1/chat/completions", tags=["OpenAI Compatible"])
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI-compatible chat completions endpoint.

    Open WebUI sends the conversation here. The last user message is extracted
    and run through the RAG pipeline. The model name is used as the collection name,
    so each Qdrant collection appears as a separate model in Open WebUI.
    """
    # Extract the last user message as the query
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found.")
    question = user_messages[-1].content

    # Use model name as collection name (each collection = one model in Open WebUI)
    # Falls back to settings.qdrant_collection if model name isn't a real collection
    collection_name = request.model if request.model != "rag-model" else request.collection

    try:
        result = await run_query(question, collection_name=collection_name)
    except Exception as exc:
        logger.exception("Chat completion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Format sources as a readable footer appended to the answer
    sources_text = ""
    if result["sources"]:
        sources_text = "\n\n---\n**Sources:**\n" + "\n".join(
            f"- `{s['metadata'].get('file_name', 'unknown')}` (score: {s['score']})"
            for s in result["sources"]
        )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["answer"] + sources_text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(question.split()),
            "completion_tokens": len(result["answer"].split()),
            "total_tokens": len(question.split()) + len(result["answer"].split()),
        },
    }
