# RBAC-Secured AI Agent Platform (FastAPI + RAG Ingestion)

A **Role-Based Access Control (RBAC)** backend and interactive web dashboard built with **FastAPI**, **SQLAlchemy**, **LangChain**, and **JWT authentication**. It secures AI document ingestion—ensuring only authorized roles can parse, chunk, embed, and inspect documents stored in the vector database.

---

## Key Features
- **Role-Based Access Control (RBAC):** Enforces a 3-tier role hierarchy (`admin: 3`, `user: 2`, `guest: 1`). Unauthenticated callers receive `401 Unauthorized`, `guest` users receive `403 Forbidden`, and `user`/`admin` roles can ingest documents and inspect stored vectors.
- **JWT Authentication:** Supports **Auth0 (`RS256`)** via `.env` or a built-in **local demo JWT (`HS256`)** flow (`POST /token`) for offline testing and demonstrations.
- **Document Processing & Chunking:** Extracts text from `.pdf`, `.txt`, `.csv`, `.docx`, and `.xlsx` files using LangChain loaders and splits text with `RecursiveCharacterTextSplitter` (`chunk_size=3000`, `chunk_overlap=300`).
- **AI Vector Embeddings:** Supports **Ollama** (`OllamaEmbeddings`) when `BASE_URL` is set, with a deterministic 384-dimensional local fallback (`LocalDemoEmbeddings`) for offline demos.
- **Vector Storage:** Stores document chunks, metadata, and embeddings in `langchain_pg_embedding` using **PostgreSQL + `pgvector`** (when `DATABASE_URL` is configured) or **SQLite** (`demo_embeddings.db`) in local demo mode.
- **Interactive Web Dashboard & Swagger UI:** Includes a dark-themed dashboard at `/` alongside FastAPI's OpenAPI Swagger UI at `/docs`.

---

## Architecture Flow

```text
Client (Web UI at / or Swagger UI at /docs)
   │
   ├─► POST /token ──► Issues signed JWT with user role (guest / user / admin)
   │
   └─► POST /generate_embeddings (File + Bearer JWT)
            │
            ├─► 1. verify_token()       → Validates JWT signature & expiration (401 if invalid)
            ├─► 2. has_permission()     → Enforces RBAC role >= user (403 for guest)
            ├─► 3. Document Loader      → Extracts text from PDF / TXT / CSV / DOCX / XLSX
            ├─► 4. split_text()         → Splits into 3,000-char chunks (300 overlap)
            ├─► 5. create_embeddings()  → Converts chunks to vector embeddings
            └─► 6. insert_embeddings()  → Stores chunks + vectors in langchain_pg_embedding
```

---

## Quick Start (Local Demo Mode)

### Prerequisites
- Python 3.11+ (tested on Python 3.13)

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/jais-create/RBAC-Secured-AI-Agent-Platform.git
cd RBAC-Secured-AI-Agent-Platform
python -m venv venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source venv/bin/activate`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Server
*(If no `.env` is configured, the app automatically runs in local demo mode using SQLite, local demo embeddings, and local JWT tokens.)*
```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open in your browser:
- **Interactive Dashboard:** `http://127.0.0.1:8000/`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### 4. Demo Accounts & Sample PDF
A ready-to-test PDF is included at `sample_docs/sample_ai_security_guide.pdf`.

| Username | Password | Role | Permission Level | Access on `/generate_embeddings` & `/embeddings` |
| :--- | :--- | :--- | :--- | :--- |
| `guest` | `guest123` | `guest` | `1` | Blocked (`403 Insufficient permissions`) |
| `user` | `user123` | `user` | `2` | Allowed (`200 OK`) |
| `admin` | `admin123` | `admin` | `3` | Allowed (`200 OK`) |

---

## API Endpoints

| Method | Endpoint | Auth Required | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | No | Interactive RBAC & Embeddings Web Dashboard |
| `GET` | `/health` | No | Returns active auth, database, and embedding backends |
| `POST` | `/token` | No | Issues a local demo JWT access token (`OAuth2` password form) |
| `POST` | `/generate_embeddings` | `user` / `admin` | Uploads a document, extracts & chunks text, creates vectors, and stores them |
| `GET` | `/embeddings` | `user` / `admin` | Lists stored document chunks, metadata, and vector previews |
| `GET` | `/docs` | No | Interactive Swagger UI |

---

## Production Configuration (`.env`)

To switch from local demo mode to **PostgreSQL + `pgvector`**, **Ollama**, and **Auth0**, create a `.env` file based on `.env.example`:

```env
DATABASE_URL=postgresql+psycopg2://username:password@localhost:5432/dbname
AUTH0_DOMAIN=your-domain.auth0.com
AUTH0_AUDIENCE=your-api-audience
JWT_ALGORITHM=RS256
EMBEDDINGS_MODEL=nomic-embed-text
BASE_URL=http://localhost:11434
```
*(Ensure `CREATE EXTENSION IF NOT EXISTS vector;` is enabled in your PostgreSQL database before starting.)*

---

## Future Roadmap
- Add a `/query` endpoint for cosine-similarity retrieval (`pgvector`) + LLM answer generation to complete the end-to-end RAG workflow.
- Add admin-only management endpoints (e.g., deleting documents or auditing logs).

---

## License
This project is licensed under the MIT License — see [LICENSE](LICENSE).
