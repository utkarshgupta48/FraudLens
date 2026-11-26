import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel

import documents as docs

# =========================================================
# 1. SETTINGS & SETUP
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "documind.db"

load_dotenv(BASE_DIR / ".env")
API_KEY = os.getenv("GROQ_API_KEY")

MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"
MAX_HISTORY = 20
TOP_K = 5

SYSTEM_PROMPT = (
    "You are DocuMind AI, a helpful, accurate assistant. Give clear, "
    "well-structured answers and be honest about uncertainty. "
    "Do not invent facts or sources."
)

RAG_PROMPT = (
    "You answer questions about the user's uploaded documents. Use ONLY "
    "the numbered excerpts below and cite each one you use, like [1] or "
    "[2][3]. If the excerpts do not contain the answer, say you could "
    "not find it in the documents. Never invent names, pages or quotes."
)

client = Groq(api_key=API_KEY) if API_KEY else None

app = FastAPI(title="DocuMind AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# 2. DATABASE HELPERS (SQLite on local disk or AWS EBS)
# =========================================================
def db():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                messages TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL)"""
        )


init_db()
docs.init_documents_db()


def load_chat_messages(chat_id: str):
    with db() as con:
        row = con.execute(
            "SELECT messages FROM conversations WHERE id = ?", (chat_id,)
        ).fetchone()
    return json.loads(row["messages"]) if row else []


def save_chat_messages(chat_id: str, messages: list):
    if not messages:
        return
    now = datetime.now(timezone.utc).isoformat()
    title = " ".join(messages[0]["content"].split())[:40]
    with db() as con:
        con.execute(
            """INSERT INTO conversations
                   (id, title, messages, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                   title = excluded.title,
                   messages = excluded.messages,
                   updated_at = excluded.updated_at""",
            (chat_id, title, json.dumps(messages), now, now),
        )


def build_rag_prompt(sources):
    if not sources:
        return RAG_PROMPT + "\n\nExcerpts:\n(No relevant excerpts found.)"
    excerpts = [
        f"[{s['n']}] ({s['document']}, page {s['page']})\n{s['text']}"
        for s in sources
    ]
    return RAG_PROMPT + "\n\nExcerpts:\n" + "\n\n".join(excerpts)


# =========================================================
# 3. REQUEST MODELS
# =========================================================
class ChatRequest(BaseModel):
    chat_id: Optional[str] = None
    text: str
    use_docs: bool = False
    images: List[str] = []
    file_names: List[str] = []


# =========================================================
# 4. API ENDPOINTS
# =========================================================
@app.get("/health")
def health_check():
    """Used by AWS Load Balancer to check if the server is alive."""
    return {
        "status": "ok",
        "storage_mode": "s3" if os.getenv("S3_BUCKET") else "local",
        "data_dir": str(DATA_DIR),
    }


@app.get("/api/chats")
def get_chats(limit: int = 30):
    with db() as con:
        rows = con.execute(
            "SELECT id, title FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str):
    messages = load_chat_messages(chat_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"id": chat_id, "messages": messages}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    with db() as con:
        con.execute("DELETE FROM conversations WHERE id = ?", (chat_id,))
    return {"deleted": True}


@app.get("/api/documents")
def list_documents():
    return docs.list_documents()


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)):
    data = await file.read()
    ok, msg = docs.add_document(file.filename, data)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


@app.delete("/api/documents/{doc_id}")
def remove_document(doc_id: str):
    docs.delete_document(doc_id)
    return {"deleted": True}


@app.post("/api/chat")
def send_message(req: ChatRequest):
    if not client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")

    chat_id = req.chat_id or str(uuid.uuid4())
    messages = load_chat_messages(chat_id)

    user_msg = {"role": "user", "content": req.text}
    if req.images:
        user_msg["images"] = req.images
    if req.file_names:
        user_msg["files"] = req.file_names

    messages.append(user_msg)
    save_chat_messages(chat_id, messages)

    try:
        system, sources = SYSTEM_PROMPT, []
        if req.use_docs:
            turns = [m["content"] for m in messages if m["role"] == "user"]
            sources = docs.search(" ".join(turns[-2:]), k=TOP_K)
            system = build_rag_prompt(sources)

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages[-MAX_HISTORY:]
        ]
        if req.images:
            history[-1]["content"] = [{"type": "text", "text": req.text}] + [
                {"type": "image_url", "image_url": {"url": u}} for u in req.images
            ]

        completion = client.chat.completions.create(
            model=VISION_MODEL if req.images else MODEL,
            messages=[{"role": "system", "content": system}, *history],
            temperature=0.7,
            max_tokens=2048,
        )
        reply_text = completion.choices[0].message.content or "No response generated."

        reply = {"role": "assistant", "content": reply_text}
        if sources:
            cited = {int(n) for n in re.findall(r"\[(\d+)\]", reply_text)}
            reply["sources"] = [s for s in sources if s["n"] in cited] or sources

        messages.append(reply)
        save_chat_messages(chat_id, messages)
        return {"chat_id": chat_id, "reply": reply, "messages": messages}

    except Exception as exc:
        messages.pop()
        save_chat_messages(chat_id, messages)
        raise HTTPException(status_code=500, detail=str(exc))