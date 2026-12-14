from sqlalchemy import create_engine, Column, Integer, String, Text, JSON, inspect, text
from fastapi import FastAPI, HTTPException, UploadFile, File, status, Depends
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from jose import jwt, JWTError, ExpiredSignatureError
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.dialects.postgresql import JSONB, UUID
from jose.exceptions import JWTClaimsError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from pathlib import Path
from starlette.requests import Request
from pgvector.sqlalchemy import Vector
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import base64
import subprocess
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
import numpy as np
import re
import requests
import secrets
import random
import logging
import json
import hashlib
import uuid
import os
import tempfile

load_dotenv()

app = FastAPI(
    title="RBAC-Secured AI Agent Platform",
    description="FastAPI + RBAC + Document Embeddings Demo. Use /token (admin/admin123, user/user123, or guest/guest123) in Authorize to test roles.",
)

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# CORS middleware settings (allows external apps like FinSight, college/school portals to call this RBAC & AI service)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:1213",
    ],
    allow_credentials=True,
    allow_methods=["POST", "GET", "OPTIONS", "HEAD"],
    allow_headers=["Authorization", "Content-Type", "Accept", "Origin", "X-Requested-With"],
    expose_headers=["*"],
    max_age=3600
)

# Error handling middleware
@app.middleware("http")
async def add_error_handling(request: Request, call_next):
    try:
        logger.debug(f"Incoming request: {request.method} {request.url}")
        safe_headers = {
            k: ("***" if k.lower() == "authorization" else v)
            for k, v in request.headers.items()
        }
        logger.debug(f"Headers: {safe_headers}")

        response = await call_next(request)

        logger.debug(f"Response status: {response.status_code}")
        return response
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": str(e)}
        )

class LocalDemoEmbeddings:
    """Deterministic 384-d n-gram feature-hashing embeddings for offline semantic search when Ollama is not configured."""
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed_query(self, text_value: str):
        tokens = re.findall(r"[a-z0-9]+", (text_value or "").lower())
        if not tokens:
            return [0.0] * self.dim
        vec = np.zeros(self.dim, dtype=np.float64)
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        return (vec / norm if norm > 0 else vec).tolist()

EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "local-demo")
OLLAMA_BASE_URL = os.getenv("BASE_URL", "").strip()
USE_OLLAMA = bool(OLLAMA_BASE_URL) and "******" not in OLLAMA_BASE_URL

if USE_OLLAMA:
    embeddings = OllamaEmbeddings(model=EMBEDDINGS_MODEL, base_url=OLLAMA_BASE_URL)
else:
    embeddings = LocalDemoEmbeddings()

# Database connection (defaults to local SQLite for quick demo if PostgreSQL URL is not set)
RAW_DB_URL = os.getenv("DATABASE_URL", "").strip()
CONNECTION_STRING = (
    RAW_DB_URL
    if RAW_DB_URL and "******" not in RAW_DB_URL
    else "sqlite:///./demo_embeddings.db"
)
IS_POSTGRES = CONNECTION_STRING.startswith("postgresql")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Auth0 Configuration (falls back to local demo JWT if AUTH0_DOMAIN is unset)
AUTH0_DOMAIN = os.getenv("AUTH0_DOMAIN", "").strip()
AUTH0_AUDIENCE = os.getenv("AUTH0_AUDIENCE", "").strip()
USE_AUTH0 = bool(AUTH0_DOMAIN) and "******" not in AUTH0_DOMAIN

AUTH0_CONFIG = {
    "Domain": AUTH0_DOMAIN,
    "Audience": AUTH0_AUDIENCE,
    "Issuer": f"https://{AUTH0_DOMAIN}/" if AUTH0_DOMAIN else "",
}

ALGORITHMS = [os.getenv("JWT_ALGORITHM", "RS256" if USE_AUTH0 else "HS256")]
DEMO_JWT_SECRET = secrets.token_urlsafe(32)
DEMO_USERS = {
    "admin": ("admin123", "admin"),
    "user": ("user123", "user"),
    "guest": ("guest123", "guest"),
}

# Fetch Auth0 public key
def get_auth0_public_key():
    url = f"https://{AUTH0_CONFIG['Domain']}/.well-known/jwks.json"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.json()

def verify_token(token: str):
    try:
        if USE_AUTH0:
            jwks = get_auth0_public_key()
            unverified_header = jwt.get_unverified_header(token)
            rsa_key = {}
            for key in jwks.get("keys", []):
                if key.get("kid") == unverified_header.get("kid"):
                    rsa_key = {
                        "kty": key["kty"],
                        "kid": key["kid"],
                        "use": key["use"],
                        "n": key["n"],
                        "e": key["e"],
                    }
                    break
            if not rsa_key:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unable to find matching Auth0 key")
            return jwt.decode(
                token,
                rsa_key,
                algorithms=ALGORITHMS,
                audience=AUTH0_CONFIG["Audience"],
                issuer=AUTH0_CONFIG["Issuer"],
            )
        return jwt.decode(token, DEMO_JWT_SECRET, algorithms=["HS256"])
    except ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")
    except (JWTError, JWTClaimsError) as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid authentication token: {exc}")

# File processing functions
def _load_temp_file(content: bytes, suffix: str, loader_factory):
    fd, temp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(temp_path, "wb") as f:
            f.write(content)
        return loader_factory(temp_path).load()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def process_pdf(file):
    return _load_temp_file(file, ".pdf", PyPDFLoader)

def process_docx(file):
    return _load_temp_file(file, ".docx", UnstructuredWordDocumentLoader)

def process_txt(file):
    return _load_temp_file(file, ".txt", lambda p: TextLoader(p, encoding="utf-8"))

def process_csv(file):
    return _load_temp_file(file, ".csv", lambda p: CSVLoader(p, encoding="utf-8"))

def process_xlsx(file):
    return _load_temp_file(file, ".xlsx", UnstructuredExcelLoader)

def ocr_image_bytes(file_bytes: bytes, suffix: str = ".png") -> str:
    """Extract text locally from PNG/JPG/WEBP images using Windows built-in WinRT OCR."""
    fd, temp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(temp_path, "wb") as f:
            f.write(file_bytes)
        ps_cmd = (
            f"$imgPath = '{temp_path.replace(chr(39), chr(39)*2)}'; "
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
            "[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null; "
            "[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType=WindowsRuntime] | Out-Null; "
            "[Windows.Media.Ocr.OcrEngine, Windows.Media, ContentType=WindowsRuntime] | Out-Null; "
            "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
            "function Await($op, $resType) { $t = $asTask.MakeGenericMethod($resType).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; return $t.Result }; "
            "$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile]); "
            "$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); "
            "$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder]); "
            "$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); "
            "$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); "
            "$ocr = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult]); "
            "$ocr.Lines | ForEach-Object { $_.Text }"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=25,
        )
        return (res.stdout or "").strip()
    except Exception as exc:
        logger.warning(f"Local WinOCR failed: {exc}")
        return ""
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def process_image(file, suffix=".png"):
    from langchain_core.documents import Document
    text_val = ocr_image_bytes(file, suffix=suffix)
    return [Document(page_content=text_val or "No readable text detected in image.")]

# Text splitting and embedding functions (small chunks so short docs & invoices split into multiple embedded vectors)
def split_text(docs, chunk_size=180, overlap=35):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = []
    for doc in docs:
        chunks.extend(text_splitter.split_text(doc.page_content))
    return chunks

def create_embeddings(text_chunks, embeddings):
    return [embeddings.embed_query(chunk) for chunk in text_chunks]

# Database model
Base = declarative_base()

class LangchainPgEmbedding(Base):
    __tablename__ = 'langchain_pg_embedding'
    if IS_POSTGRES:
        id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
        pageContent = Column(String, name='pageContent')
        file_metadata = Column(JSONB, name='metadata')
        embedding = Column(Vector, name='embedding')
    else:
        id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
        pageContent = Column(Text, name='pageContent')
        file_metadata = Column(JSON, name='metadata')
        embedding = Column(Text, name='embedding')
    equipment_id = Column(Integer, name='equipment_id')
    document_id = Column(Integer, name='document_id')

# Database connection setup
engine_kwargs = {} if IS_POSTGRES else {"connect_args": {"check_same_thread": False}}
engine = create_engine(CONNECTION_STRING, **engine_kwargs)
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(bind=engine)

def alter_table_add_columns():
    existing_cols = {col["name"] for col in inspect(engine).get_columns("langchain_pg_embedding")}
    with engine.begin() as conn:
        if "equipment_id" not in existing_cols:
            conn.execute(text("ALTER TABLE langchain_pg_embedding ADD COLUMN equipment_id INTEGER"))
        if "document_id" not in existing_cols:
            conn.execute(text("ALTER TABLE langchain_pg_embedding ADD COLUMN document_id INTEGER"))

def insert_embeddings(text_chunks, embeddings_list, document_id, equipment_id, metadata):
    db = SessionLocal()
    try:
        for chunk, emb in zip(text_chunks, embeddings_list):
            row = LangchainPgEmbedding(
                pageContent=chunk,
                file_metadata=metadata,
                embedding=emb if IS_POSTGRES else json.dumps(emb),
                equipment_id=equipment_id,
                document_id=document_id,
            )
            db.add(row)
        db.commit()
    finally:
        db.close()

# RBAC Functions
def get_user_role(token_payload):
    roles = token_payload.get('https://******.com/roles') or token_payload.get('roles', [])
    tenants = token_payload.get('https://******.com/mywai_tenants', [])
    
    if "admin" in roles:
        return "admin"
    elif "user" in roles or tenants:
        return "user"
    return "guest"

def has_permission(role, required_role):
    role_hierarchy = {"admin": 3, "user": 2, "guest": 1}
    return role_hierarchy.get(role, 0) >= role_hierarchy.get(required_role, 0)

class EmbeddingResponse(BaseModel):
    message: str
    role: str
    chunks_stored: int
    document_id: int
    equipment_id: int
    database_backend: str
    chunk_previews: List[Dict[str, Any]] = []

class ExtractDocumentRequest(BaseModel):
    name: str
    mimeType: Optional[str] = "application/pdf"
    base64Data: Optional[str] = None
    textContent: Optional[str] = None

class QueryPredictionRequest(BaseModel):
    query: str
    top_k: int = 3
    app_scope: Optional[str] = None

# Domain datasets demonstrating cross-app RBAC (FinSight, College Portal, School Portal)
APP_DOMAIN_RECORDS = {
    "finsight": [
        {
            "id": "FS-101",
            "title": "Q4 GST Compliance Filing - Client A",
            "min_role": "user",
            "risk_level": "Medium",
            "summary": "GSTR-3B reconciliation pending for 2 vendor invoices (₹48,500 ITC mismatch). Predicted delay risk if unresolved before 20th.",
        },
        {
            "id": "FS-102",
            "title": "Tax Audit Anomaly - High-Value Cash Ledger",
            "min_role": "admin",
            "risk_level": "High",
            "summary": "Confidential partner-only alert: 3 cash vouchers above statutory threshold flagged for Section 40A(3) review.",
        },
        {
            "id": "FS-103",
            "title": "TDS Return Forecast - FY Quarter",
            "min_role": "user",
            "risk_level": "Low",
            "summary": "94% on-time compliance trend; predicted zero late-fee exposure based on current challan velocity.",
        },
    ],
    "college": [
        {
            "id": "COL-201",
            "title": "B.Tech AI & DS - Semester Attendance & GPA",
            "min_role": "user",
            "risk_level": "Low",
            "summary": "Faculty view: 88% cohort attendance; predicted 92% placement readiness for top-quartile students.",
        },
        {
            "id": "COL-202",
            "title": "Scholarship & Fee Waiver Audit (Confidential)",
            "min_role": "admin",
            "risk_level": "Medium",
            "summary": "Admin/Dean only: 4 scholarship applications flagged for income-certificate re-verification.",
        },
    ],
    "school": [
        {
            "id": "SCH-301",
            "title": "Class 10 Math & Science Progress Trend",
            "min_role": "user",
            "risk_level": "Medium",
            "summary": "Teacher view: 6 students dropped >12% in practice tests; remedial tutoring predicted to raise pass rate by +18%.",
        },
        {
            "id": "SCH-302",
            "title": "Student Safeguarding & Parent Escalation Log",
            "min_role": "admin",
            "risk_level": "High",
            "summary": "Principal-only restricted record: 2 chronic-absence alerts requiring counselor follow-up.",
        },
    ],
}

def _build_prediction_summary(query: str, matches: list) -> dict:
    if not matches:
        return {
            "prediction": "No matching embedded documents found yet. Upload a file or load sample domain data first.",
            "risk_signal": "Unknown",
            "confidence": 0.0,
        }
    combined_text = " ".join(m["text_preview"].lower() for m in matches)
    high_terms = ["anomaly", "overdue", "high", "violation", "blocked", "escalation", "mismatch", "chronic", "drop"]
    med_terms = ["pending", "review", "remedial", "delay", "flag", "audit", "warning"]
    pos_terms = ["compliant", "on-time", "ready", "allowed", "success", "94%", "92%"]

    high_hits = sum(1 for t in high_terms if t in combined_text)
    med_hits = sum(1 for t in med_terms if t in combined_text)
    pos_hits = sum(1 for t in pos_terms if t in combined_text)
    top_sim = matches[0]["similarity"]

    if high_hits > 0:
        risk_signal = "High Attention / Action Needed"
        prediction = (
            f"Based on top {len(matches)} embedded chunk(s) (best similarity {top_sim:.2f}), "
            "anomalies or risk indicators were detected—prioritize compliance/audit review before deadline."
        )
    elif med_hits > 0:
        risk_signal = "Moderate / Monitor"
        prediction = (
            f"Based on top {len(matches)} embedded chunk(s) (best similarity {top_sim:.2f}), "
            "pending or moderate-risk items exist—timely follow-up is predicted to prevent escalation."
        )
    elif pos_hits > 0:
        risk_signal = "Low / Positive Trend"
        prediction = (
            f"Based on top {len(matches)} embedded chunk(s) (best similarity {top_sim:.2f}), "
            "indicators show healthy compliance and positive trajectory."
        )
    else:
        risk_signal = "Informational"
        prediction = (
            f"Matched {len(matches)} relevant document chunk(s) for '{query}' (top cosine similarity {top_sim:.2f}). "
            "In full production RAG, these chunks are sent to the LLM for final synthesis."
        )
    return {
        "prediction": prediction,
        "risk_signal": risk_signal,
        "confidence": round(max(0.0, min(1.0, top_sim)), 4),
    }

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    index_path = Path(__file__).parent / "static" / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>UI not found. Open <a href='/docs'>/docs</a></h1>", status_code=200)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))

@app.get("/health")
def health_check():
    return {
        "status": "running",
        "auth_mode": "auth0" if USE_AUTH0 else "local-demo-jwt",
        "database_backend": "postgresql+pgvector" if IS_POSTGRES else "sqlite-demo",
        "embeddings_backend": "ollama" if USE_OLLAMA else "local-demo",
        "docs_url": "/docs",
    }

@app.get("/embeddings")
def list_embeddings(limit: int = 20, token: str = Depends(oauth2_scheme)):
    token_payload = verify_token(token)
    user_role = get_user_role(token_payload)
    if not has_permission(user_role, "user"):
        raise HTTPException(status_code=403, detail="Insufficient permissions")

    db = SessionLocal()
    try:
        rows = db.query(LangchainPgEmbedding).limit(limit).all()
        items = []
        for row in reversed(rows):
            vec = row.embedding if isinstance(row.embedding, list) else json.loads(row.embedding or "[]")
            preview = ", ".join(f"{v:.4f}" for v in vec[:5])
            text_val = row.pageContent or ""
            items.append({
                "id": str(row.id),
                "document_id": row.document_id,
                "equipment_id": row.equipment_id,
                "metadata": row.file_metadata or {},
                "text_preview": text_val[:180] + ("..." if len(text_val) > 180 else ""),
                "vector_preview": f"[{preview}, ...] ({len(vec)} dims)",
            })
        return {"role": user_role, "items": items}
    finally:
        db.close()

@app.get("/verify")
def verify_access(required_role: str = "user", token: str = Depends(oauth2_scheme)):
    """Reusable RBAC verification endpoint any external app (FinSight, College, School) can call."""
    token_payload = verify_token(token)
    user_role = get_user_role(token_payload)
    allowed = has_permission(user_role, required_role)
    if not allowed:
        raise HTTPException(
            status_code=403,
            detail=f"Access denied: role '{user_role}' lacks '{required_role}' permission",
        )
    return {
        "authenticated": True,
        "subject": token_payload.get("sub", "unknown"),
        "role": user_role,
        "required_role": required_role,
        "allowed": True,
    }

@app.get("/apps/records")
def get_app_domain_records(app_name: str = "finsight", token: str = Depends(oauth2_scheme)):
    """Real-time RBAC filtering across multiple app domains (finsight, college, school)."""
    token_payload = verify_token(token)
    user_role = get_user_role(token_payload)
    if not has_permission(user_role, "user"):
        raise HTTPException(
            status_code=403,
            detail=f"RBAC blocked '{user_role}' from accessing {app_name} records",
        )

    key = app_name.lower().strip()
    if key not in APP_DOMAIN_RECORDS:
        raise HTTPException(status_code=400, detail="Unknown app_name. Choose finsight, college, or school.")

    visible_records = [
        rec for rec in APP_DOMAIN_RECORDS[key]
        if has_permission(user_role, rec["min_role"])
    ]
    restricted_count = len(APP_DOMAIN_RECORDS[key]) - len(visible_records)
    return {
        "app": key,
        "role": user_role,
        "visible_count": len(visible_records),
        "restricted_count": restricted_count,
        "records": visible_records,
    }

@app.post("/query_predictions")
def query_embeddings_and_predict(req: QueryPredictionRequest, token: str = Depends(oauth2_scheme)):
    """Semantic cosine-similarity search over stored embeddings + grounded risk/trend prediction."""
    token_payload = verify_token(token)
    user_role = get_user_role(token_payload)
    if not has_permission(user_role, "user"):
        raise HTTPException(status_code=403, detail="Insufficient permissions to query AI embeddings")

    query_text = (req.query or "").strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query text cannot be empty")

    q_vec = np.array(embeddings.embed_query(query_text), dtype=np.float64)
    q_norm = np.linalg.norm(q_vec)

    db = SessionLocal()
    try:
        rows = db.query(LangchainPgEmbedding).all()
        scored = []
        for row in rows:
            meta = row.file_metadata or {}
            if req.app_scope and meta.get("app_scope") and meta.get("app_scope") != req.app_scope:
                continue
            raw_vec = row.embedding if isinstance(row.embedding, list) else json.loads(row.embedding or "[]")
            if not raw_vec or len(raw_vec) != len(q_vec):
                continue
            d_vec = np.array(raw_vec, dtype=np.float64)
            d_norm = np.linalg.norm(d_vec)
            sim = float(np.dot(q_vec, d_vec) / (q_norm * d_norm)) if (q_norm > 0 and d_norm > 0) else 0.0
            text_val = row.pageContent or ""
            scored.append({
                "document_id": row.document_id,
                "similarity": round(sim, 4),
                "metadata": meta,
                "text_preview": text_val[:260] + ("..." if len(text_val) > 260 else ""),
            })

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        top_matches = scored[: max(1, min(req.top_k, 10))]
        insight = _build_prediction_summary(query_text, top_matches)
        return {
            "role": user_role,
            "query": query_text,
            "total_vectors_searched": len(scored),
            "matches": top_matches,
            "insight": insight,
        }
    finally:
        db.close()

@app.post("/token")
def login_for_demo_token(form_data: OAuth2PasswordRequestForm = Depends()):
    if USE_AUTH0:
        raise HTTPException(status_code=400, detail="Local /token is disabled when Auth0 is configured")
    user_entry = DEMO_USERS.get(form_data.username)
    if not user_entry or user_entry[0] != form_data.password:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid demo username or password")
    role = user_entry[1]
    payload = {
        "sub": form_data.username,
        "roles": [role],
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
    }
    access_token = jwt.encode(payload, DEMO_JWT_SECRET, algorithm="HS256")
    return {"access_token": access_token, "token_type": "bearer", "role": role}

def _parse_inr_number(raw: str) -> Optional[float]:
    if not raw:
        return None
    cleaned = re.sub(r"[^\d.]", "", raw)
    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None

def _extract_structured_fields(filename: str, full_text: str) -> Dict[str, Any]:
    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
    upper = full_text.upper()

    gstin_match = re.search(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", upper)
    pan_match = re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", upper)
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", full_text)
    phone_match = re.search(r"(?:\+91[\s-]?)?[6-9]\d{9}\b", full_text)
    date_match = re.search(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b",
        full_text,
    )
    inv_match = re.search(
        r"(?:invoice\s*(?:no|number|#)|inv\s*no|ref(?:erence)?\s*(?:no|#)|bill\s*no)[:\s#-]*([A-Za-z0-9/_-]+)",
        full_text,
        re.IGNORECASE,
    )
    period_match = re.search(
        r"(?:period|fy|month|quarter)[:\s-]*([A-Za-z0-9\s/-]{3,28})",
        full_text,
        re.IGNORECASE,
    )

    def find_amount(patterns):
        for pat in patterns:
            m = re.search(pat, full_text, re.IGNORECASE)
            if m:
                val = _parse_inr_number(m.group(1))
                if val is not None:
                    return val
        return None

    taxable = find_amount([
        r"(?:stated\s+)?taxable\s*(?:value|amount|total)[\s:'=-₹INRRs.]*([\d,]+(?:\.\d+)?)"
    ])
    cgst = find_amount([r"(?:stated\s+)?cgst(?:\s*\([^)]*\)|\s*@?\s*\d+%)?[\s:'=-₹INRRs.]*([\d,]+(?:\.\d+)?)"])
    sgst = find_amount([r"(?:stated\s+)?sgst(?:\s*\([^)]*\)|\s*@?\s*\d+%)?[\s:'=-₹INRRs.]*([\d,]+(?:\.\d+)?)"])
    igst = find_amount([r"(?:stated\s+)?igst(?:\s*\([^)]*\)|\s*@?\s*\d+%)?[\s:'=-₹INRRs.]*([\d,]+(?:\.\d+)?)"])
    total = find_amount([
        r"(?:invoice\s*printed\s*grand\s*total|printed\s*grand\s*total|grand\s*total|total\s*amount|invoice\s*total|closing\s*balance|net\s*payable)[\s:'=-₹INRRs.]*([\d,]+(?:\.\d+)?)"
    ])
    gst_amount = None
    if any(v is not None for v in (cgst, sgst, igst)):
        gst_amount = round((cgst or 0.0) + (sgst or 0.0) + (igst or 0.0), 2)

    if not gstin_match:
        gstin_fallback = re.search(r"gstin[:.\s'\-]+([A-Z0-9][A-Z0-9\s]{12,18})", upper)
        gstin_val = re.sub(r"\s+", "", gstin_fallback.group(1))[:15] if gstin_fallback else "Not found in document"
    else:
        gstin_val = gstin_match.group(0)

    lower = full_text.lower()
    if "bank statement" in lower or "opening balance" in lower or "ifsc" in lower:
        category = "Bank Statements"
    elif "pan" in lower and "income tax department" in lower:
        category = "PAN Card"
    elif "gst registration" in lower or "form gst reg" in lower:
        category = "GST Registration Certificate"
    elif "purchase" in lower:
        category = "Purchase Invoices"
    elif "audit" in lower:
        category = "Audit Reports"
    elif "balance sheet" in lower:
        category = "Balance Sheets"
    elif "tds" in lower or "form 16" in lower:
        category = "TDS Certificates"
    elif "invoice" in lower or "gstin" in lower or "tax" in lower:
        category = "Sales Invoices"
    else:
        category = "Other Financial Documents"

    party_name = "Not found in document"
    counterparty = "Not found in document"
    for ln in lines[:15]:
        m_sup = re.match(r"^(?:vendor|supplier|issuer|from|seller|account\s*holder|name|party)[:\s-]+(.+)$", ln, re.IGNORECASE)
        if m_sup and party_name == "Not found in document":
            party_name = m_sup.group(1).strip()
            continue
        m_rec = re.match(r"^(?:recipient|buyer|billed\s*to|bill\s*to|customer|to|client)[:\s-]+(.+)$", ln, re.IGNORECASE)
        if m_rec and counterparty == "Not found in document":
            counterparty = m_rec.group(1).strip()
    if party_name == "Not found in document" and lines:
        party_name = lines[0][:120]

    anomalies = []
    if taxable is not None and total is not None and gst_amount is not None:
        expected = round(taxable + gst_amount, 2)
        if abs(expected - total) > 1.0:
            anomalies.append(
                f"Arithmetic variance: Taxable ({taxable}) + GST ({gst_amount}) = {expected}, differs from Total ({total})."
            )

    inferred_type = "Private Limited"
    if "llp" in lower:
        inferred_type = "LLP"
    elif "proprietor" in lower:
        inferred_type = "Proprietorship"
    elif "partnership" in lower:
        inferred_type = "Partnership"

    verbatim_lines = lines[:25]
    briefing_preview = " ".join(lines[:6])[:420]
    return {
        "documentTitle": lines[0][:120] if lines else filename,
        "detectedCategory": category,
        "partyName": party_name,
        "counterpartyName": counterparty,
        "inferredEntityType": inferred_type,
        "pan": pan_match.group(0) if pan_match else "Not found in document",
        "gstin": gstin_val,
        "email": email_match.group(0) if email_match else "Not found in document",
        "phone": phone_match.group(0) if phone_match else "Not found in document",
        "address": "Not found in document",
        "city": "Not found in document",
        "state": "Not found in document",
        "pinCode": "Not found in document",
        "invoiceOrRefNo": inv_match.group(1).strip() if inv_match else "Not found in document",
        "documentDate": date_match.group(0) if date_match else "Not found in document",
        "period": period_match.group(1).strip() if period_match else "Not found in document",
        "taxableValue": taxable,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "gstAmount": gst_amount,
        "totalAmount": total,
        "verbatimLineItems": verbatim_lines,
        "anomaliesDetected": anomalies,
        "executiveBriefing": (
            f"Verbatim extraction from {filename} ({len(lines)} lines, {len(full_text)} chars): {briefing_preview}"
        ),
    }

@app.post("/extract_document")
def extract_and_embed_document(req: ExtractDocumentRequest):
    """Extract verbatim text & structured fields from uploaded FinSight documents, chunk them, and store embeddings."""
    ext = req.name.split(".")[-1].lower() if "." in req.name else "txt"
    full_text = ""

    if req.textContent and req.textContent.strip():
        full_text = req.textContent
    elif req.base64Data:
        clean_b64 = re.sub(r"^data:[^;]+;base64,", "", req.base64Data.strip(), flags=re.IGNORECASE)
        raw_bytes = base64.b64decode(clean_b64)
        if ext == "pdf":
            docs = process_pdf(raw_bytes)
            full_text = "\n".join(d.page_content for d in docs)
        elif ext == "csv":
            docs = process_csv(raw_bytes)
            full_text = "\n".join(d.page_content for d in docs)
        elif ext in ("txt", "json", "md", "log"):
            full_text = raw_bytes.decode("utf-8", errors="replace")
        elif ext in ("png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"):
            full_text = ocr_image_bytes(raw_bytes, suffix=f".{ext}")
            if not full_text:
                full_text = (
                    f"Image OCR read 0 text lines from {req.name}. Ensure the text is clear or configure GEMINI_API_KEY."
                )
        else:
            full_text = (
                f"Uploaded binary file: {req.name} ({len(raw_bytes)} bytes, MIME: {req.mimeType})."
            )
    else:
        raise HTTPException(status_code=400, detail="Either textContent or base64Data must be provided.")

    if not full_text.strip():
        full_text = f"No extractable text layer found in {req.name} (scanned image PDF without OCR text layer)."

    splitter = RecursiveCharacterTextSplitter(chunk_size=180, chunk_overlap=35)
    text_chunks = splitter.split_text(full_text) or [full_text]
    embeddings_list = create_embeddings(text_chunks, embeddings)

    document_id, equipment_id = random.randint(1, 10000), random.randint(1, 10000)
    metadata = {"source": "finsight-scanner", "blobType": ext, "filename": req.name}
    insert_embeddings(text_chunks, embeddings_list, document_id, equipment_id, metadata)

    chunk_previews = [
        {
            "chunk_index": idx + 1,
            "chars": len(chunk),
            "text": chunk,
            "vector_preview": [round(v, 4) for v in vec[:6]],
            "vector_dim": len(vec),
        }
        for idx, (chunk, vec) in enumerate(zip(text_chunks, embeddings_list))
    ]
    extracted = _extract_structured_fields(req.name, full_text)
    return {
        "extracted": extracted,
        "fullText": full_text,
        "chunks": chunk_previews,
        "chunks_stored": len(text_chunks),
        "document_id": document_id,
        "modelUsed": "local-langchain-extractor+embeddings",
    }

@app.post("/generate_embeddings", response_model=EmbeddingResponse)
async def generate_embeddings(file: UploadFile = File(...), token: str = Depends(oauth2_scheme)):
    try:
        logger.info(f"Processing file: {file.filename}")

        token_payload = verify_token(token)
        user_role = get_user_role(token_payload)

        if not has_permission(user_role, "user"):
            raise HTTPException(status_code=403, detail="Insufficient permissions")

        alter_table_add_columns()

        file_extension = file.filename.split('.')[-1].lower()
        file_content = await file.read()

        processors = {
            "pdf": process_pdf,
            "docx": process_docx,
            "txt": process_txt,
            "csv": process_csv,
            "xlsx": process_xlsx,
            "png": lambda b: process_image(b, ".png"),
            "jpg": lambda b: process_image(b, ".jpg"),
            "jpeg": lambda b: process_image(b, ".jpeg"),
            "webp": lambda b: process_image(b, ".webp"),
        }
        if file_extension not in processors:
            raise HTTPException(status_code=400, detail="Unsupported file type")

        file_processed = processors[file_extension](file_content)
        text_chunks = split_text(file_processed)
        embeddings_list = create_embeddings(text_chunks, embeddings)

        document_id, equipment_id = random.randint(1, 10000), random.randint(1, 10000)
        metadata = {"source": "blob", "blobType": file_extension, "filename": file.filename}

        insert_embeddings(text_chunks, embeddings_list, document_id, equipment_id, metadata)
        chunk_previews = [
            {
                "chunk_index": idx + 1,
                "chars": len(chunk),
                "text": chunk,
                "vector_preview": [round(v, 4) for v in vec[:6]],
                "vector_dim": len(vec),
            }
            for idx, (chunk, vec) in enumerate(zip(text_chunks, embeddings_list))
        ]
        return EmbeddingResponse(
            message="Embeddings created and stored successfully!",
            role=user_role,
            chunks_stored=len(text_chunks),
            document_id=document_id,
            equipment_id=equipment_id,
            database_backend="postgresql+pgvector" if IS_POSTGRES else "sqlite-demo",
            chunk_previews=chunk_previews,
        )

    except HTTPException as he:
        logger.error(f"HTTP Exception: {he}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)

