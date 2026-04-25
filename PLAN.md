# Adaptive Knowledge Graph Learning System — Implementation Plan

## Vision

A domain-agnostic adaptive learning platform where a user uploads any document (research paper, textbook chapter, lecture notes, etc.), the system extracts concepts and their relationships, builds a persistent knowledge graph in Neo4j, and uses that graph — enriched with spaced repetition memory decay and per-user performance data — to generate targeted study sessions and flashcards.

---

## Branch

```
feat/knowledge-graph-pipeline
```

---

## Phase 0 — Codebase Cleanup

**Goal**: Remove domain-specific GRE code and dead placeholders so the codebase is a clean slate for the new system.

### 0.1 Backend Cleanup

- Delete `backend/seed_data.py` (GRE-specific seed words)
- Delete `backend/engine/rl_interface.py` (disabled RL stub, never used)
- Delete `backend/routes/words.py` (GRE word CRUD endpoints)
- Delete `backend/routes/study.py` (GRE flashcard session endpoints)
- Gut `backend/routes/settings.py` — keep only the settings that will remain relevant (daily goal, session size); remove GRE-specific fields
- Gut `backend/routes/progress.py` — remove GRE cluster/deck-specific logic; keep the data shape generic
- Rewrite `backend/database.py` — drop all GRE-specific tables (`words`, `word_edges`, `word_states`, `review_log`, `user_stats`, `session_log`); this file will be replaced by Neo4j connection management
- Delete `backend/models.py` GRE-specific Pydantic models; start a fresh `models.py` with only generic shapes
- Clean up `backend/main.py` — remove GRE route registrations

### 0.2 Frontend Cleanup

- Delete `frontend/src/app/gre-vocab/` entirely (all 6 pages + layout)
- Delete `frontend/src/components/GREVocabSidebar.tsx`
- Delete the ML demo static data files: `frontend/src/data/concepts.ts`, `edges.ts`, `extracted.ts`, `sources.ts`
- Delete the orphaned route stub area (`frontend/src/app/app/(shell)/`) — it will be rebuilt properly
- Rewrite `frontend/src/app/page.tsx` landing page — strip GRE/marketing claims that don't match the new system
- Move `playwright` from `dependencies` to `devDependencies` in `package.json`
- Remove the 7 hardcoded `http://localhost:8000` strings; replace with `process.env.NEXT_PUBLIC_API_URL`

### 0.3 Environment Config

- Add `.env.example` for both backend and frontend
- Frontend: `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_NEO4J_BROWSER_URL`
- Backend: `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `OPENAI_API_KEY` (or chosen LLM provider), `UPLOAD_DIR`

---

## Phase 1 — Document Ingestion Pipeline

**Goal**: Accept uploaded files in any common format, extract clean plain text from them, and store both the original file and extracted text.

### 1.1 Supported Formats (in order of priority)

| Format | Extraction Method |
|--------|------------------|
| PDF | `pdfplumber` (layout-aware) with `pypdf` fallback |
| DOCX | `python-docx` |
| TXT / MD | Direct read |
| PPTX | `python-pptx` (iterate slides, extract text frames) |
| Images (JPG, PNG) | `pytesseract` OCR via Tesseract |
| HTML | `BeautifulSoup` — strip tags, extract body text |

### 1.2 Backend: Upload Service

New file: `backend/services/ingestion.py`

Responsibilities:
- Receive multipart file upload
- Detect MIME type
- Route to the correct extractor
- Clean extracted text: normalize whitespace, remove headers/footers/page numbers, deduplicate repeated boilerplate
- Return structured `DocumentText` object: `{ doc_id, filename, raw_text, page_count, word_count, created_at }`

New route: `POST /api/documents/upload`
- Saves original file to `UPLOAD_DIR/{doc_id}/original.{ext}`
- Saves extracted text to `UPLOAD_DIR/{doc_id}/extracted.txt`
- Returns `DocumentText` + status

New route: `GET /api/documents` — list all uploaded documents with metadata
New route: `GET /api/documents/{doc_id}` — single document metadata + extraction preview
New route: `DELETE /api/documents/{doc_id}` — removes file and all associated graph nodes

### 1.3 Storage

For now: local filesystem for binary files, SQLite for document metadata (doc_id, filename, status, word_count, timestamps). This decouples file storage concerns from the graph database.

Document status lifecycle: `uploaded → extracting → extracted → processing → ready → error`

---

## Phase 2 — Concept & Relationship Extraction

**Goal**: Given extracted plain text, identify concepts (domain-agnostic) and directed relationships between them, producing a structured graph payload ready to insert into Neo4j.

### 2.1 Extraction Strategy

Use an LLM (Claude via Anthropic API or OpenAI) with a structured output prompt. Two-pass approach:

**Pass 1 — Concept Extraction**

Chunk text into overlapping windows (~1500 tokens, 200-token overlap). For each chunk, prompt the model to extract:
```
- concept_name (canonical, lowercase, noun phrase)
- aliases (other names used in the text for this same concept)
- definition (1–2 sentences as stated or implied in the text)
- domain_hint (the model's best guess: e.g. "machine learning", "biology", "economics")
- importance_score (0–1 float based on mention frequency and centrality in the chunk)
```

Deduplicate concepts across chunks using fuzzy string matching + embedding cosine similarity (to catch "neural net" vs "neural network" vs "ANN").

**Pass 2 — Relationship Extraction**

For each pair of concepts that co-occur in at least one chunk, prompt the model to identify relationships:
```
- source_concept
- target_concept
- relationship_type: one of [PREREQUISITE_OF, PART_OF, CONTRASTS_WITH, LEADS_TO, EXAMPLE_OF, DEFINED_BY, USED_IN]
- confidence (0–1)
- evidence (the sentence(s) that imply this relationship)
```

Only persist relationships with confidence ≥ 0.6.

### 2.2 Backend: Extraction Service

New file: `backend/services/extraction.py`

- `extract_concepts(text: str, doc_id: str) -> List[Concept]`
- `extract_relationships(concepts: List[Concept], text: str) -> List[Relationship]`
- `run_extraction_pipeline(doc_id: str)` — orchestrates both passes, writes results to Neo4j

New route: `POST /api/documents/{doc_id}/extract` — triggers extraction (async, returns job_id)
New route: `GET /api/documents/{doc_id}/extraction-status` — polls job status
New route: `GET /api/documents/{doc_id}/concepts` — returns extracted concepts for review

### 2.3 Human Review Step (Optional but Important)

Before concepts are committed to the knowledge graph, expose them in the UI for a lightweight review:
- Accept concept as-is
- Edit name / definition / aliases
- Merge two concepts (duplicates the model missed)
- Reject concept (noise, not worth learning)
- Override relationship type or flip direction

This review step populates a `reviewed: bool` flag on each concept node in Neo4j.

---

## Phase 3 — Neo4j Knowledge Graph

**Goal**: Persist concepts, relationships, document provenance, and user performance data in Neo4j. This graph is the central data store for the learning system.

### 3.1 Graph Schema (Node Labels & Relationship Types)

**Nodes**

| Label | Key Properties |
|-------|---------------|
| `Concept` | `id`, `name`, `aliases[]`, `definition`, `domain`, `importance_score`, `reviewed` |
| `Document` | `id`, `filename`, `word_count`, `upload_date`, `domain_hint` |
| `User` | `id`, `name`, `created_at` |
| `StudySession` | `id`, `started_at`, `ended_at`, `xp_earned` |
| `FlashCard` | `id`, `front`, `back`, `card_type` (definition/relationship/application) |

**Relationships**

| Type | From → To | Properties |
|------|-----------|------------|
| `PREREQUISITE_OF` | Concept → Concept | `confidence`, `evidence` |
| `PART_OF` | Concept → Concept | `confidence` |
| `CONTRASTS_WITH` | Concept ↔ Concept | `confidence` |
| `LEADS_TO` | Concept → Concept | `confidence` |
| `EXAMPLE_OF` | Concept → Concept | `confidence` |
| `EXTRACTED_FROM` | Concept → Document | `mention_count`, `first_page` |
| `HAS_CARD` | Concept → FlashCard | — |
| `REVIEWED` | User → Concept | `last_reviewed_at`, `stability`, `difficulty`, `retrievability`, `repetitions`, `lapses`, `efactor`, `next_due` |
| `PARTICIPATED_IN` | User → StudySession | — |
| `INCLUDED_IN` | FlashCard → StudySession | `result` (knew/forgot/skip), `response_time_ms` |

### 3.2 Backend: Graph Service

New file: `backend/services/graph.py`

- `upsert_concept(concept: Concept)` — MERGE on concept name, update properties
- `upsert_relationship(rel: Relationship)` — MERGE on (source, target, type)
- `get_concept_subgraph(concept_id, depth=2)` — returns neighbourhood for viz
- `get_prerequisites(concept_id)` — recursive PREREQUISITE_OF traversal
- `get_learning_order(doc_id)` — topological sort of prerequisites for a document's concepts
- `get_weakest_concepts(user_id, limit=10)` — concepts with lowest retrievability (due for review)
- `update_review_state(user_id, concept_id, result)` — applies SM-2 delta to `REVIEWED` relationship properties

New file: `backend/db/neo4j_client.py`

- Connection pool via `neo4j` Python driver
- Context manager for session/transaction handling
- Retry logic on transient errors

New routes under `GET/POST /api/graph/*`:
- `GET /api/graph/document/{doc_id}` — full concept graph for a document
- `GET /api/graph/concept/{concept_id}` — subgraph centred on a concept
- `GET /api/graph/learning-order/{doc_id}` — ordered list of concepts by prerequisites
- `GET /api/graph/weakest` — user's weakest concepts across all documents

### 3.3 Memory Decay on the Graph

The `REVIEWED` relationship stores the full SM-2 state per (user, concept) pair:

- `stability` — how long the memory lasts (days)
- `difficulty` — inherent hardness of the concept
- `retrievability` — `e^(−t/stability)` — computed at query time from `last_reviewed_at`
- `efactor` — ease factor (SM-2 multiplier)
- `next_due` — pre-computed next review date

The existing `backend/engine/memory.py` SM-2 logic is kept and adapted to write to Neo4j instead of SQLite.

---

## Phase 4 — Study Session & Flashcard Generation

**Goal**: Use the knowledge graph to generate contextual, targeted flashcards and assemble a session that respects prerequisite order and prioritises weak concepts.

### 4.1 Flashcard Types

| Type | Front | Back |
|------|-------|------|
| `definition` | "What is {concept}?" | Definition from graph node |
| `prerequisite` | "What must you understand before {concept}?" | List of prerequisite concept names |
| `relationship` | "How does {A} relate to {B}?" | Relationship type + evidence sentence |
| `application` | "Give an example of {concept} in use." | Example pulled from document text (LLM-generated or extracted) |
| `contrast` | "How does {A} differ from {B}?" | Contrast relationship evidence |

Cards are generated once per concept (lazy, on first session request) and cached as `FlashCard` nodes in Neo4j.

### 4.2 Session Assembly

New file: `backend/engine/scheduler.py` (rewritten)

Session assembly algorithm:
1. Fetch all concepts the user is due to review (retrievability < threshold, sorted ascending)
2. Fill remaining session slots with new concepts from the document, ordered by learning order (prerequisites first)
3. Interleave: never show two concepts from the same prerequisite chain back-to-back
4. Return ordered list of `(concept_id, card_id, card_type)`

New routes:
- `POST /api/sessions/start` — creates `StudySession` node, returns ordered card list
- `POST /api/sessions/{session_id}/review` — records result, applies SM-2 update to `REVIEWED` edge, returns next card
- `POST /api/sessions/{session_id}/end` — closes session, returns summary (XP, accuracy, concepts strengthened)

### 4.3 Prerequisite-Aware Flagging

If a user consistently fails a concept, check its prerequisite chain. If any prerequisite has low retrievability, surface it: *"You may be struggling with {concept} because {prerequisite} needs review first."* Return this as a `prerequisite_alert` field in the review response.

---

## Phase 5 — Frontend Rebuild

**Goal**: Replace the current GRE Vocab and ML Demo UIs with a coherent app built around the new pipeline.

### 5.1 Pages / Routes

| Route | Purpose |
|-------|---------|
| `/` | Landing page (simplified, accurate to actual features) |
| `/upload` | Document upload + format support info + upload progress |
| `/documents` | List of uploaded documents with status badges |
| `/documents/{id}` | Document detail: concept review UI (accept/merge/reject) |
| `/graph` | Full knowledge graph visualisation (D3, reusing `GraphSvg.tsx`) |
| `/graph/{doc_id}` | Per-document subgraph |
| `/study` | Start a study session — pick document or "all due" |
| `/study/session` | Flashcard session UI (reuse existing card flip + swipe) |
| `/progress` | Per-concept mastery grid, memory decay curves, session history |
| `/settings` | Daily goal, session size, notifications |

### 5.2 Key Components to Keep / Reuse

- `GraphSvg.tsx` — keep, generalise node colouring from mastery data
- `frontend/src/lib/memory.ts` — keep the forgetting curve utilities
- Card flip animation and swipe gesture logic from `gre-vocab/study/page.tsx` — extract into a reusable `<FlashCard />` component
- Progress charts (Chart.js wrappers) — keep, feed with new data shapes
- Global CSS design system (`globals.css`) — keep entirely

### 5.3 API Layer

Create `frontend/src/lib/api.ts` as a single typed API client:
- All fetch calls go through this file
- Base URL from `process.env.NEXT_PUBLIC_API_URL`
- Typed request/response shapes matching backend Pydantic models
- Centralised error handling

---

## Phase 6 — Polish & Production Hardening

### 6.1 Error Handling & Edge Cases

- Extraction failure (LLM API timeout, malformed response) — graceful fallback with retry
- Empty document (image-only PDF with no OCR text) — surface helpful error in UI
- Duplicate document upload detection (SHA-256 hash check before processing)
- Circular prerequisites in graph — detect during ingestion, warn user in concept review UI
- Session with zero due cards — "nothing due today" state with earliest next-due time

### 6.2 Testing

- Backend: pytest suite for extraction service (mock LLM responses), SM-2 update logic, session scheduler, Neo4j graph operations (use Neo4j test container)
- Frontend: Playwright e2e for upload → extract → study flow
- Unit tests for `memory.ts` forgetting curve utilities

### 6.3 Developer Experience

- `docker-compose.yml` — Neo4j + backend + frontend with hot reload
- Seed script: upload a sample document, run extraction, populate graph — so any developer can get a working state in one command
- Move Playwright to `devDependencies`

---

## Execution Order Summary

```
Phase 0  →  Phase 1  →  Phase 2  →  Phase 3  →  Phase 4  →  Phase 5  →  Phase 6
Cleanup     Ingestion   Extraction   Neo4j        Flashcards   Frontend     Polish
            Pipeline    Pipeline     Graph        & Sessions   Rebuild      & Tests
```

Each phase is independently deployable and testable before the next begins. Phases 1–3 are purely backend and can proceed without touching the frontend. Phase 5 can be scaffolded in parallel with Phase 4 once the API contracts are agreed.

---

## Open Decisions (To Resolve Before Starting)

1. **LLM provider**: Claude (Anthropic API) vs OpenAI GPT-4o — affects extraction prompt design and cost model
2. **Chunking strategy**: Fixed token windows vs semantic paragraph splitting — affects extraction quality for dense academic text
3. **Neo4j hosting**: Local Docker for dev, AuraDB free tier for staging, or self-hosted?
4. **Auth**: Is single-user (local) sufficient for now, or does multi-user support need to be designed in from Phase 3?
5. **Async job queue**: For long-running extractions — use FastAPI `BackgroundTasks` (simple, no infra) or a proper queue (Celery + Redis)? The former is fine for single-user, the latter needed for multi-user.
6. **Concept review step**: Is the human-in-the-loop review mandatory before graph population, or optional (auto-commit with low confidence threshold)?
