# Helix SROP — Mohd Saalim

## Setup

```bash
git clone <your-repo>
cd helix-srop
uv sync
cp .env.example .env  # fill in GOOGLE_API_KEY
uv run python -m app.rag.ingest --path docs/
uv run uvicorn app.main:app --reload
```

## Quick Test

```bash
SESSION=$(curl -s -X POST localhost:8000/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u_demo", "plan_tier": "pro"}' | jq -r .session_id)

curl -s -X POST localhost:8000/v1/chat/$SESSION \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I rotate a deploy key?"}' | jq .
```

## Architecture

```text
      [User]
        │
        ▼ (POST /v1/chat)
 [FastAPI Router]
        │
        ▼
 [pipeline.run()] ◄──────► [SQLite (Sessions, Traces, Messages)]
        │
        ▼ (Dynamic Context Injection)
 [ADK root_agent]
      /       \
     ▼         ▼
[knowledge] [account]
     │         │
[search_docs] [mock APIs]
     │
     ▼
 [ChromaDB]
```

## Design Decisions

### State persistence
I used **Pattern 3 (Context Injection)** because it cleanly decouples the database layer from the ADK layer. Instead of writing complex ADK session service adapters or rebuilding agent memory from scratch per turn, the pipeline simply pulls the `SessionState` JSON from SQLite and dynamically injects the context directly into the user prompt. This is extremely robust and ensures atomic transactions.

### Chunking strategy
I used **heading-aware chunking** (with sentence-aware sub-chunking fallback) because Markdown documentation is inherently structured by sections. A fixed-size strategy would split code blocks or sentences in half, whereas heading-based chunking preserves semantic integrity.

### Vector store choice
I chose **ChromaDB** because it provides local, persistent vector storage out-of-the-box without requiring a separate Docker container or cloud service, perfectly fitting the constraints and simplicity required for this assignment.

## Known Limitations

- **Mock Data**: The `account_agent` relies on deterministic mock functions rather than a live external backend.
- **No Streaming**: Responses are currently synchronous; production systems typically stream UI responses via Server-Sent Events (SSE) to lower perceived latency.
- **No True Auth**: The API blindly trusts the `user_id` passed by the client instead of validating a JWT bearer token.

## What I'd Do With More Time

- Implement full API streaming (SSE) via FastAPI's `StreamingResponse` for immediate token playback to the UI.
- Add strict output guardrails using a secondary validation agent to ensure the LLM never hallucinates account tiers or security policies.
- Implement proper DB migrations using Alembic instead of `create_all()`.

## Time Spent

| Phase | Time |
|-------|------|
| Setup + DB + FastAPI boilerplate | 45 min |
| RAG ingest + search_docs | 60 min |
| ADK agents | 45 min |
| pipeline.py + state persistence | 60 min |
| Tests | 45 min |
| README & Refactoring | 15 min |
| **Total** | **4 hours 30 min** |

## Extensions Completed

- [ ] E1: Idempotency
- [ ] E2: Escalation agent
- [ ] E3: Streaming SSE
- [ ] E4: Reranking
- [ ] E5: Guardrails
- [ ] E6: Docker
- [ ] E7: Eval harness
