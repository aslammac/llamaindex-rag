# LlamaIndex RAG — FastAPI + Qdrant

A production-ready Retrieval-Augmented Generation (RAG) API built with:

- **LlamaIndex** — document parsing, embedding, retrieval
- **FastAPI** — REST API
- **Qdrant** — vector database
- **OpenAI** — embeddings (`text-embedding-3-small`) and LLM (`gpt-4o-mini`)

---

## Quick Start

### 1. Clone & configure

```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

### 2. Start Qdrant

```bash
docker compose up -d
```

### 3. Create a virtual env & install deps

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

Open the interactive docs at **http://localhost:8000/docs**

---

## API Reference

| Method   | Path          | Description                |
| -------- | ------------- | -------------------------- |
| `GET`    | `/health`     | Service status & config    |
| `POST`   | `/ingest`     | Upload & index documents   |
| `POST`   | `/query`      | Query the RAG pipeline     |
| `DELETE` | `/collection` | Wipe all indexed documents |

### Ingest documents

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@sample.pdf" \
  -F "files=@notes.txt"
```

### Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this document about?"}'
```

### Wipe collection

```bash
curl -X DELETE http://localhost:8000/collection
```

---

## Project Layout

```
llamaindex-demo/
├── app/
│   ├── main.py          # FastAPI app & routes
│   ├── config.py        # Pydantic settings (reads .env)
│   ├── qdrant_store.py  # Qdrant client & vector store setup
│   ├── ingestion.py     # Document loading & indexing pipeline
│   └── query_engine.py  # RAG retrieval + LLM query engine
├── docker-compose.yml   # Local Qdrant instance
├── requirements.txt
└── .env.example
```

---

## Environment Variables

| Variable            | Default                  | Description                  |
| ------------------- | ------------------------ | ---------------------------- |
| `OPENAI_API_KEY`    | _(required)_             | Your OpenAI API key          |
| `QDRANT_HOST`       | `localhost`              | Qdrant host                  |
| `QDRANT_PORT`       | `6333`                   | Qdrant port                  |
| `QDRANT_COLLECTION` | `rag_documents`          | Collection name              |
| `EMBED_MODEL`       | `text-embedding-3-small` | OpenAI embedding model       |
| `LLM_MODEL`         | `gpt-4o-mini`            | OpenAI chat model            |
| `TOP_K`             | `5`                      | Number of chunks to retrieve |
