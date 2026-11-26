# DocuMind AI

DocuMind AI is a full-stack, cloud-ready Retrieval-Augmented Generation (RAG) chatbot powered by the **Groq API**, **FastAPI**, **Streamlit**, and **AWS**. Users can have general AI conversations, attach images for vision analysis, and upload PDF documents to ask questions with verifiable page-level citations (`[1]`, `[2]`).

---

## Architecture

```text
User Browser ──▶ Streamlit Frontend (app.py, Port 8501)
                        │  HTTP REST API
                        ▼
                 FastAPI Backend (backend.py, Port 8000)
                  ├── Groq API (Text & Vision LLMs)
                  ├── RAG Engine (PyMuPDF + BM25 Search)
                  ├── Amazon S3 via IAM Role (PDF Storage)
                  └── Amazon EBS Volume (SQLite Database)
```

---

## Tech Stack

* **Frontend:** Streamlit
* **Backend:** FastAPI, Uvicorn, Pydantic
* **AI & RAG:** Groq API (`openai/gpt-oss-20b` for text, `qwen/qwen3.8-27b` for vision), PyMuPDF (`pymupdf`), custom BM25 ranking
* **Database & Storage:** SQLite (metadata, chat history, text chunks), Amazon S3 (PDF files via `boto3`)
* **Cloud Infrastructure (AWS):**
  * **Amazon VPC:** Isolated network and Security Group firewall rules
  * **Amazon EC2:** Hosts the FastAPI backend and Streamlit frontend
  * **Amazon EBS:** Persistent storage volume for the SQLite database (`DATA_DIR`)
  * **Amazon S3:** Private bucket for uploaded PDF documents
  * **AWS IAM:** Keyless EC2 Instance Role granting scoped S3 access (no hardcoded AWS keys)

---

## Project Structure

```text
DocuMind-AI/
├── app.py                  # Streamlit frontend UI
├── backend.py              # FastAPI REST API server
├── documents.py            # PDF validation, chunking, and BM25 RAG search
├── services/
│   ├── __init__.py
│   └── s3_storage.py       # S3 storage handler (with local fallback)
├── .streamlit/
│   └── config.toml         # Dark theme configuration
├── tests/                  # Automated tests
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check endpoint (returns status & storage mode) |
| `GET` | `/api/chats` | List recent chat sessions |
| `GET` | `/api/chats/{chat_id}` | Load message history for a specific chat |
| `DELETE` | `/api/chats/{chat_id}` | Delete a chat session |
| `POST` | `/api/chat` | Send a prompt (with optional images/RAG toggle) and receive an AI reply |
| `GET` | `/api/documents` | List all uploaded PDF documents |
| `POST` | `/api/documents` | Upload, validate, chunk, and index a PDF |
| `DELETE` | `/api/documents/{doc_id}` | Delete a document, its chunks, and its stored PDF |

Interactive API documentation is available at `http://<host>:8000/docs`.

---

## Environment Variables

Create a `.env` file in the project root (never commit this file to Git):

```env
GROQ_API_KEY=your_groq_api_key_here
BACKEND_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)

# Optional (used on AWS deployment)
S3_BUCKET=your-private-s3-bucket-name
AWS_REGION=ap-south-1
DATA_DIR=/mnt/ebs-data
```

---

## Local Setup & Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/utkarshgupta48/DocuMind-AI.git
   cd DocuMind-AI
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Add your `.env` file** with your `GROQ_API_KEY`.

4. **Start the FastAPI Backend (Terminal 1):**
   ```bash
   uvicorn backend:app --reload
   ```

5. **Start the Streamlit Frontend (Terminal 2):**
   ```bash
   streamlit run app.py
   ```

6. Open **http://localhost:8501** in your browser.

---

## AWS Deployment Summary

1. Create a private **S3 Bucket** in `ap-south-1`.
2. Create an **IAM Role** for EC2 with S3 read/write permissions for that bucket.
3. Configure a **VPC Security Group** allowing ports `22` (SSH), `8000` (FastAPI), and `8501` (Streamlit).
4. Launch an Ubuntu **EC2** instance with the IAM Role attached and mount an extra **EBS** volume for `DATA_DIR`.
5. Clone the repository, set environment variables (`GROQ_API_KEY`, `S3_BUCKET`, `DATA_DIR`), and run both `uvicorn` and `streamlit` on `0.0.0.0`.

---

## Known Limitations

* Scanned image-only PDFs are rejected because OCR is not currently enabled.
* Maximum PDF upload size is capped at 20 MB to keep memory usage lightweight on small EC2 instances.
* SQLite is designed for single-node setups; scaling across multiple EC2 instances behind an Auto Scaling Group requires migrating metadata storage to a shared database (such as MongoDB or Amazon RDS).