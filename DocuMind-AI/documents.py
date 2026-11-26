"""
documents.py - document ingestion and retrieval for DocuMind AI
================================================================

This module is the "document brain" of the app. It has no Streamlit
code in it, so it can be tested on its own and reused later.

THE PIPELINE (the RAG workflow from your project brief)
-------------------------------------------------------
    1. Upload  : the user gives us the raw bytes of a PDF
    2. Extract : PyMuPDF reads the text of every page
    3. Chunk   : each page is cut into small overlapping passages
    4. Store   : passages go into SQLite, tagged with document + page
    5. Search  : BM25 ranks all passages and returns the best few
    6. app.py  : the best passages are sent to the Groq LLM, which
                 writes the answer

WHY EVERY PASSAGE KEEPS ITS DOCUMENT NAME AND PAGE NUMBER
---------------------------------------------------------
Citations must never be invented. Because the name and page are
stored next to the text, the app can show exactly where a passage
came from. The LLM never decides what the page number is; we read
it back from the database.

STATE MANAGEMENT (important for the AWS part of the project)
------------------------------------------------------------
Right now everything is local: PDFs in data/uploads and passages
in SQLite. That works for ONE machine. With an Auto Scaling Group
(several EC2 instances), each instance would have its own private
copy, which breaks. The plan is:

    - PDF files        -> a private S3 bucket
                          (change add_document, delete_document,
                          get_page_text)
    - passages / index -> shared storage
                          (change the SQL in this file)

Those functions are the only places that touch storage, so the
change stays contained.
"""

import hashlib   # SHA-256 fingerprint, used to detect duplicate uploads
import math      # log() for the BM25 formula
import re        # regular expressions, used to split text into words
import sqlite3   # built-in database, same one the chat history uses
import uuid      # random unique ids for documents

from collections import Counter   # counts how often each word appears
from datetime import datetime, timezone
from pathlib import Path
import os
from services import s3_storage

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
# __file__ is this file's location, so "data" always sits next to
# documents.py, no matter which folder you launch Streamlit from.
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent / "data"))

# Original PDFs are kept here (later: S3).
UPLOAD_DIR = DATA_DIR / "uploads"

# Same database file the conversations use.
DB_PATH = DATA_DIR / "documind.db"

# Reject bigger files (protects memory on a small server).
MAX_FILE_MB = 20

# Target size of one passage, in characters (about 150 words).
CHUNK_CHARS = 900

# How much neighbouring passages share (explained in chunk_text).
CHUNK_OVERLAP = 150

# Very common words carry no meaning for search ("the", "is",
# "what"). If we kept them, a question like "what is the policy"
# would match almost every passage.
STOPWORDS = set(
    "a an and are as at be by for from has have how i in is it its "
    "of on or that the this to was what when where which who why "
    "will with you your about can do does me my tell please give "
    "explain".split()
)


# ---------------------------------------------------------------
# DATABASE SETUP
# ---------------------------------------------------------------
def _conn():
    """Open a database connection.

    The leading underscore means "internal helper": other files
    are not supposed to call it.
    """
    # Make sure the folders exist.
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)

    # Wait up to 10 seconds if the database file is busy.
    db = sqlite3.connect(DB_PATH, timeout=10)

    # Lets us read columns by name: row["page"].
    db.row_factory = sqlite3.Row

    # SQLite ignores foreign keys unless you switch them on for
    # every connection. We need this so that deleting a document
    # also deletes its passages (ON DELETE CASCADE).
    db.execute("PRAGMA foreign_keys = ON")
    return db


def init_documents_db():
    """Create the two tables if they do not exist yet.

    Safe to call on every app start.
    """
    # "with" commits the changes automatically when the block ends.
    with _conn() as db:

        # One row per uploaded PDF.
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                size_bytes INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL
            )
            """
        )

        # One row per passage. Many passages belong to one
        # document. "page" starts at 1, like a printed page.
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL
                    REFERENCES documents(id) ON DELETE CASCADE,
                page INTEGER NOT NULL,
                text TEXT NOT NULL
            )
            """
        )

        # An index makes "find all passages of document X" fast.
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_doc "
            "ON chunks(doc_id)"
        )


# ---------------------------------------------------------------
# STEP 2: TEXT EXTRACTION
# ---------------------------------------------------------------
def _extract_pages(data):
    """Read a PDF (given as bytes).

    Returns a list with ONE cleaned text string per page.
    Raises ValueError with a readable reason if the PDF cannot
    be used.
    """
    # PyMuPDF is imported inside the function (not at the top of
    # the file) so the rest of this module can still be imported
    # and tested without it installed.
    import pymupdf

    try:
        # stream=data means "open from memory"; filetype tells
        # PyMuPDF that the bytes are a PDF.
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(
            f"could not be opened as a PDF ({exc})"
        ) from exc

    # "with" makes sure the PDF is closed afterwards.
    with pdf:
        if pdf.needs_pass:
            raise ValueError("is password-protected")

        # page.get_text("text") returns the page's plain text.
        # " ".join(text.split()) collapses every run of spaces
        # and newlines into one space, which removes the ugly
        # line breaks PDFs put in the middle of sentences.
        return [
            " ".join(page.get_text("text").split())
            for page in pdf
        ]


# ---------------------------------------------------------------
# STEP 3: CHUNKING
# ---------------------------------------------------------------
def chunk_text(text, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    """Cut one page of text into passages of about `size` chars.

    Why chunk at all? Sending a whole PDF to the LLM is slow,
    expensive and hits its length limit. Instead we send only the
    few passages that match the question.

    Why overlap? If an answer sits across the boundary of two
    chunks, the shared `overlap` characters make sure at least
    one chunk contains the whole sentence.

    Example with size=10 and overlap=3 on "ABCDEFGHIJKLMNOP":
        chunk 1 = ABCDEFGHIJ
        chunk 2 =        HIJKLMNOP
    (chunk 2 starts 3 characters before chunk 1 ended)
    """
    # Normalise whitespace again (harmless if already clean).
    text = " ".join(text.split())

    chunks = []
    start = 0

    while start < len(text):
        # Tentative end of this chunk.
        end = min(start + size, len(text))

        # If we are not at the very end, try to finish on a
        # sentence or word boundary so words are not cut in
        # half. We only look in the second half of the window
        # (start + size // 2 ... end) so chunks never get tiny.
        if end < len(text):
            window_start = start + size // 2

            # Last full stop in the window.
            cut = text.rfind(". ", window_start, end)

            # Otherwise, the last space in the window.
            if cut == -1:
                cut = text.rfind(" ", window_start, end)

            # Keep the "." or the space inside this chunk.
            if cut != -1:
                end = cut + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        # Reached the end of the page text.
        if end >= len(text):
            break

        # The next chunk starts `overlap` characters before this
        # one ended. max(..., start + 1) guarantees the loop
        # always moves forward, so it can never get stuck.
        start = max(end - overlap, start + 1)

    return chunks


# ---------------------------------------------------------------
# STEPS 1-4 COMBINED: ADD A DOCUMENT
# ---------------------------------------------------------------
def add_document(filename, data):
    """Validate, read, chunk and store one PDF.

    Returns a pair (ok, message):
        ok      -> True or False
        message -> text to show the user

    Returning a message instead of raising an error lets the page
    show friendly feedback.
    """
    # --- validation ---------------------------------------------
    # Every real PDF starts with the bytes "%PDF". This catches a
    # .txt file that someone simply renamed to .pdf.
    if not data.startswith(b"%PDF"):
        return False, f"{filename} is not a valid PDF file."

    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return False, f"{filename} is larger than {MAX_FILE_MB} MB."

    # --- duplicate check ----------------------------------------
    # A SHA-256 hash is a fingerprint of the file's content. Same
    # content gives the same hash, even if the file is renamed.
    # (The UNIQUE column in the table enforces this as well.)
    file_hash = hashlib.sha256(data).hexdigest()

    with _conn() as db:
        duplicate = db.execute(
            "SELECT 1 FROM documents WHERE file_hash = ?",
            (file_hash,),
        ).fetchone()

    if duplicate:
        return False, f"{filename} is already uploaded."

    # --- extraction ---------------------------------------------
    try:
        pages = _extract_pages(data)
    except ValueError as exc:
        return False, f"{filename} {exc}."

    # --- chunking -----------------------------------------------
    # Build a list of (page_number, passage_text) pairs, going
    # through every page (numbered from 1) and every passage on
    # that page.
    rows = []
    for page_number, page_text in enumerate(pages, 1):
        for piece in chunk_text(page_text):
            rows.append((page_number, piece))

    if not rows:
        # Scanned PDFs are pictures of text. PyMuPDF cannot read
        # pictures; that needs OCR.
        return False, (
            f"{filename} has no extractable text. It may be a "
            "scanned document; OCR is not supported yet."
        )

    # --- storage ------------------------------------------------
    doc_id = str(uuid.uuid4())

    s3_storage.save_file(f"uploads/{doc_id}.pdf", data)

    uploaded_at = datetime.now(timezone.utc).isoformat()

    with _conn() as db:
        db.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
            (
                doc_id,
                filename,
                file_hash,
                len(data),
                len(pages),
                uploaded_at,
            ),
        )

        # executemany inserts every passage in one go, which is
        # much faster than a loop of single inserts.
        db.executemany(
            "INSERT INTO chunks (doc_id, page, text) "
            "VALUES (?, ?, ?)",
            [(doc_id, page, piece) for page, piece in rows],
        )

    # Count pages that had no text at all, to tell the user.
    blank_pages = sum(1 for text in pages if not text)
    note = ""
    if blank_pages:
        note = f" ({blank_pages} page(s) had no text)"

    return True, (
        f"{filename}: {len(pages)} pages, "
        f"{len(rows)} passages indexed{note}."
    )


# ---------------------------------------------------------------
# DOCUMENT MANAGEMENT: LIST, VIEW, DELETE
# ---------------------------------------------------------------
def list_documents():
    """Return all documents (newest first) as dictionaries."""
    with _conn() as db:
        rows = db.execute(
            # The sub-select counts the passages of each document.
            """
            SELECT
                d.id,
                d.filename,
                d.size_bytes,
                d.page_count,
                d.uploaded_at,
                (
                    SELECT COUNT(*)
                    FROM chunks c
                    WHERE c.doc_id = d.id
                ) AS chunk_count
            FROM documents d
            ORDER BY d.uploaded_at DESC
            """
        ).fetchall()

    return [dict(row) for row in rows]


def get_page_text(doc_id, page_number):
    """Return the extracted text of one page.

    Used by the "View extracted text" section.
    """
    import pymupdf

    path = UPLOAD_DIR / f"{doc_id}.pdf"
    if not path.exists():
        return ""

    with pymupdf.open(path) as pdf:
        # Reject page numbers outside the document.
        if not 1 <= page_number <= len(pdf):
            return ""

        # PyMuPDF counts pages from 0, but people (and our
        # database) count from 1.
        page = pdf[page_number - 1]
        return " ".join(page.get_text("text").split())


def delete_document(doc_id):
    """Remove a document: its row, its passages and its PDF."""
    with _conn() as db:
        # The passages are deleted too (ON DELETE CASCADE).
        db.execute(
            "DELETE FROM documents WHERE id = ?",
            (doc_id,),
        )

    # missing_ok=True means "no error if the file is already gone".
    s3_storage.delete_file(f"uploads/{doc_id}.pdf")


# ---------------------------------------------------------------
# STEP 5: SEARCH (BM25)
# ---------------------------------------------------------------
def _tokens(text):
    """Split text into lowercase words and drop stopwords.

    Example: "The Cat" -> ["cat"]
    """
    # \w+ matches runs of letters and digits (it also works for
    # non-English text).
    words = re.findall(r"\w+", text.lower())
    return [word for word in words if word not in STOPWORDS]


def search(query, k=5):
    """Find the k passages that best match `query`.

    It searches ALL uploaded documents at once, so a question can
    pull passages from several PDFs. That is what "cross-document
    questions" means here.

    The algorithm is BM25, the classic keyword-ranking formula
    used by search engines. Intuition for one passage's score:
        - it scores higher when it contains the question's words
        - rare words count more than common ones (IDF)
        - repeating a word helps, with diminishing returns (k1)
        - long passages are slightly penalised (b)

    Returns a list of dictionaries with the keys:
        n         rank of the passage, starting at 1
        document  file name
        page      page number
        text      the passage itself
        score     BM25 score

    Only passages that share at least one meaningful word with
    the question are returned, so an unrelated question gives an
    empty list instead of random text.
    """
    # A set: each question word is counted once.
    query_terms = set(_tokens(query))

    # The question was made only of stopwords.
    if not query_terms:
        return []

    # Load every passage together with its document's name.
    # (Fine for a learning project. For thousands of PDFs you
    # would precompute and cache this.)
    with _conn() as db:
        rows = db.execute(
            """
            SELECT c.page, c.text, d.filename
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            """
        ).fetchall()

    if not rows:
        return []

    # The words of each passage.
    docs_tokens = [_tokens(row["text"]) for row in rows]

    # N = number of passages, and the average passage length
    # (the "or 1" avoids dividing by zero).
    total = len(rows)
    avg_len = sum(len(tokens) for tokens in docs_tokens) / total or 1

    # doc_freq[word] = in how many passages the word appears.
    # set(tokens) counts a passage once per word, and
    # "& query_terms" keeps only words from the question.
    doc_freq = Counter()
    for tokens in docs_tokens:
        doc_freq.update(set(tokens) & query_terms)

    # Standard BM25 constants:
    #   k1 controls how fast repetition stops helping
    #   b  controls how strongly long passages are penalised
    k1 = 1.5
    b = 0.75

    scored = []

    for row, tokens in zip(rows, docs_tokens):
        # How many times each word occurs in this passage.
        counts = Counter(tokens)
        score = 0.0

        for term in query_terms:
            freq = counts.get(term, 0)

            # This question word is not in the passage.
            if not freq:
                continue

            # IDF: small when the word is in many passages,
            # large when it is rare.
            idf = math.log(
                1 + (total - doc_freq[term] + 0.5)
                / (doc_freq[term] + 0.5)
            )

            # The BM25 score of one word in one passage.
            length_factor = 1 - b + b * len(tokens) / avg_len
            score += (
                idf * freq * (k1 + 1)
                / (freq + k1 * length_factor)
            )

        if score > 0:
            scored.append((score, row))

    # Best score first.
    scored.sort(key=lambda item: item[0], reverse=True)

    # Keep the top k and number them from 1.
    results = []
    for rank, (score, row) in enumerate(scored[:k], 1):
        results.append(
            {
                "n": rank,
                "document": row["filename"],
                "page": row["page"],
                "text": row["text"],
                "score": round(score, 3),
            }
        )

    return results