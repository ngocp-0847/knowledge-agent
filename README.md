# Knowledge Agent

AI Personal Knowledge Agent that ingests content from Slack, GitHub, and local documents, stores them as vector embeddings, and answers questions using LangGraph-orchestrated RAG.

## Architecture

```
┌─────────────┐     ┌──────────┐     ┌──────────────┐
│  Slack API   │────▶│  RQ Queue │────▶│  Chunker +   │
│  GitHub API  │────▶│  Workers  │────▶│  Embeddings  │
└─────────────┘     └──────────┘     └──────┬───────┘
                                            │
                                            ▼
┌─────────────┐     ┌──────────┐     ┌──────────────┐
│  FastAPI     │────▶│ LangGraph│────▶│  PostgreSQL   │
│  /query      │    │  Agent   │    │  + pgvector   │
└─────────────┘     └──────────┘     └──────────────┘
                         │
                         ▼
                    ┌──────────┐
                    │  Redis   │
                    │ Sessions │
                    └──────────┘
```

## Quick Start

### 1. Start Infrastructure

```bash
docker compose up -d
```

### 2. Install Dependencies

```bash
pip install -e .
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 4. Run the API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Start RQ Workers

```bash
# Slack worker (higher priority)
rq worker slack_ingestion --url redis://localhost:6379

# GitHub worker
rq worker github_ingestion --url redis://localhost:6379
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/ingest/slack` | Trigger Slack batch ingestion |
| `POST` | `/ingest/github` | Trigger GitHub batch ingestion |
| `POST` | `/query` | Ask a question |
| `GET` | `/jobs/{job_id}` | Check ingestion job status |
| `GET` | `/health` | Health check |

### Example: Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What was discussed about the auth migration?"}'
```

### Example: Trigger Slack Ingestion

```bash
curl -X POST http://localhost:8000/ingest/slack \
  -H "Content-Type: application/json" \
  -d '{"channels": ["engineering", "general"]}'
```

## Project Structure

```
src/
├── agent/          # LangGraph workflow, state, tools
├── ingestion/      # Slack, GitHub ingesters + chunker
├── storage/        # pgvector store + Redis memory
├── queue/          # RQ job workers
└── api/            # FastAPI endpoints
```

## Stack

- **Python 3.11+** with type hints throughout
- **LangGraph** for agent orchestration
- **PostgreSQL + pgvector** for vector storage
- **Redis + RQ** for job queues and session memory
- **OpenAI** for embeddings (text-embedding-3-small) and LLM
- **FastAPI** for the API layer
- **structlog** for structured logging
