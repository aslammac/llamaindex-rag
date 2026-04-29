"""
Redis-backed chat session management.

Data model
----------
rag:session:{session_id}          → JSON string of session metadata
rag:session:{session_id}:messages → Redis list of JSON message objects (newest at tail)
rag:session_index                 → Redis sorted set  score=timestamp  member=session_id
"""
import json
import time
import uuid
from typing import Optional

import redis as _redis

from app.config import settings

SESSION_TTL_SECONDS = 60 * 60 * 24 * 30   # 30 days
MAX_SESSIONS = 200                          # cap per instance
MAX_MESSAGES_PER_SESSION = 500

# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def _get_redis() -> _redis.Redis:
    return _redis.from_url(settings.redis_url, decode_responses=True)


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------

def _meta_key(session_id: str) -> str:
    return f"rag:session:{session_id}"

def _msg_key(session_id: str) -> str:
    return f"rag:session:{session_id}:messages"

INDEX_KEY = "rag:session_index"


# ---------------------------------------------------------------------------
# Session CRUD
# ---------------------------------------------------------------------------

def create_session(title: str = "New Chat") -> dict:
    """Create a new session and return its metadata dict."""
    r = _get_redis()
    session_id = str(uuid.uuid4())
    now = time.time()
    meta = {
        "id": session_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
        "message_count": 0,
    }
    pipe = r.pipeline()
    pipe.set(_meta_key(session_id), json.dumps(meta), ex=SESSION_TTL_SECONDS)
    pipe.zadd(INDEX_KEY, {session_id: now})
    pipe.expire(INDEX_KEY, SESSION_TTL_SECONDS)
    pipe.execute()

    # Trim oldest sessions if we exceed cap
    _trim_session_index(r)
    return meta


def get_session(session_id: str) -> Optional[dict]:
    r = _get_redis()
    raw = r.get(_meta_key(session_id))
    return json.loads(raw) if raw else None


def list_sessions(limit: int = 50) -> list[dict]:
    """Return the most recent `limit` sessions, newest first."""
    r = _get_redis()
    ids = r.zrevrange(INDEX_KEY, 0, limit - 1)
    sessions = []
    for sid in ids:
        raw = r.get(_meta_key(sid))
        if raw:
            sessions.append(json.loads(raw))
    return sessions


def delete_session(session_id: str) -> bool:
    r = _get_redis()
    pipe = r.pipeline()
    pipe.delete(_meta_key(session_id))
    pipe.delete(_msg_key(session_id))
    pipe.zrem(INDEX_KEY, session_id)
    results = pipe.execute()
    return bool(results[0])


def update_session_title(session_id: str, title: str) -> None:
    r = _get_redis()
    raw = r.get(_meta_key(session_id))
    if not raw:
        return
    meta = json.loads(raw)
    meta["title"] = title[:80]
    meta["updated_at"] = time.time()
    r.set(_meta_key(session_id), json.dumps(meta), ex=SESSION_TTL_SECONDS)


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

def append_message(session_id: str, role: str, content: str,
                   mode: str = "rag",
                   rag_sources: list | None = None,
                   web_sources: list | None = None) -> None:
    """Append a message to a session's history."""
    r = _get_redis()
    msg = {
        "role": role,          # "user" | "assistant"
        "content": content,
        "mode": mode,
        "rag_sources": rag_sources or [],
        "web_sources": web_sources or [],
        "ts": time.time(),
    }
    msg_key = _msg_key(session_id)
    pipe = r.pipeline()
    pipe.rpush(msg_key, json.dumps(msg))
    # Trim to max messages (keep newest MAX_MESSAGES_PER_SESSION)
    pipe.ltrim(msg_key, -MAX_MESSAGES_PER_SESSION, -1)
    pipe.expire(msg_key, SESSION_TTL_SECONDS)
    pipe.execute()

    # Update metadata count + updated_at + refresh TTL
    raw = r.get(_meta_key(session_id))
    if raw:
        meta = json.loads(raw)
        meta["message_count"] = meta.get("message_count", 0) + 1
        meta["updated_at"] = time.time()
        r.set(_meta_key(session_id), json.dumps(meta), ex=SESSION_TTL_SECONDS)
        # Update sorted set score too (for ordering by last activity)
        r.zadd(INDEX_KEY, {session_id: meta["updated_at"]})


def get_messages(session_id: str) -> list[dict]:
    """Return all messages for a session (oldest first)."""
    r = _get_redis()
    raw_list = r.lrange(_msg_key(session_id), 0, -1)
    return [json.loads(m) for m in raw_list]


def export_session_markdown(session_id: str) -> str:
    """Render a session as a Markdown string."""
    meta = get_session(session_id)
    messages = get_messages(session_id)
    if not meta:
        return "# Session not found"

    import datetime
    created = datetime.datetime.fromtimestamp(meta["created_at"]).strftime("%Y-%m-%d %H:%M")
    lines = [f"# {meta['title']}", f"_Created: {created}_", ""]

    for msg in messages:
        role_label = "**You**" if msg["role"] == "user" else "**Assistant**"
        lines.append(f"{role_label}: {msg['content']}")
        lines.append("")

        if msg.get("web_sources"):
            lines.append("*Web sources:*")
            for i, s in enumerate(msg["web_sources"], 1):
                lines.append(f"- [{i}] [{s.get('title','')}]({s.get('url','')})")
            lines.append("")

        if msg.get("rag_sources"):
            lines.append("*Document sources:*")
            for s in msg["rag_sources"]:
                fname = (s.get("metadata") or {}).get("file_name", "unknown")
                lines.append(f"- {fname} (score: {s.get('score', '')})")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _trim_session_index(r: _redis.Redis) -> None:
    """Remove oldest sessions beyond MAX_SESSIONS."""
    count = r.zcard(INDEX_KEY)
    if count > MAX_SESSIONS:
        oldest = r.zrange(INDEX_KEY, 0, count - MAX_SESSIONS - 1)
        for sid in oldest:
            r.delete(_meta_key(sid))
            r.delete(_msg_key(sid))
        r.zrem(INDEX_KEY, *oldest)
