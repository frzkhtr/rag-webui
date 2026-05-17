# RAG Pipeline WebUI

A web application for document ingestion and question-answering using Retrieval-Augmented Generation (RAG). Upload your documents, embed them into a vector store, and chat with them through a clean browser interface.

---

## Features

- **Multi-format document ingestion** — Source code (30+ languages), PDF directories, and WhatsApp chat exports
- **ChromaDB vector store** — Create named collections or reuse existing ones
- **LLM-powered answers** — Queries are answered using semantic search + an LLM via OpenRouter (or any OpenAI-compatible API)
- **User authentication** — JWT-based login/signup with admin approval gate
- **Admin panel** — Approve or remove users from a management dashboard
- **Per-user RAG configuration** — Each user sets their own API keys, model, ChromaDB connection, chunk size, score threshold, etc.
- **Chat history** — Conversation is persisted per user in SQLite
- **In-chat uploads** — Upload more documents to the active collection without leaving the chat window
- **Drag-and-drop file upload** — Zip a folder and drop it in to embed an entire directory

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| Frontend | Jinja2 templates + Vanilla JS |
| Auth | JWT (`python-jose`) + `passlib` (sha256_crypt) |
| Database | SQLite via SQLAlchemy |
| Vector store | ChromaDB (HTTP client) |
| Embeddings | OpenAI-compatible API (via OpenRouter by default) |
| LLM | ChatOpenRouter / any OpenRouter model |
| RAG framework | LangChain + langchain-classic |

---

## Project Structure

```
rag_pipeline/
├── pipeline.py              # Core RAG classes (DocumentReader, EmbeddingManager, RAGpipeline)
├── docker-compose.yml       # Webapp + ChromaDB services
└── webui/
    ├── app.py               # FastAPI routes
    ├── auth.py              # JWT & password hashing
    ├── database.py          # SQLAlchemy models
    ├── rag_wrapper.py       # Per-user RAGpipeline session manager
    ├── requirements.txt
    ├── Dockerfile
    ├── static/style.css
    └── templates/           # Jinja2 HTML templates
```

---

## Installation

### Option 1 — Local (conda)

**Prerequisites:** conda with an `llm_rag` environment already created.

```bash
# 1. Clone / navigate to the project
cd rag_pipeline/webui

# 2. Activate the environment and install dependencies
conda activate llm_rag
pip install -r requirements.txt

# 3. Start ChromaDB (or point to an existing instance via the config UI)
docker run -d -p 9193:8000 chromadb/chroma:latest

# 4. Run the app
uvicorn app:app --reload --port 8000
```

Open `http://localhost:8000` in your browser.

---

### Option 2 — Docker Compose (recommended)

Runs both the web app and ChromaDB together with a single command.

**Prerequisites:** Docker and Docker Compose installed.

```bash
# From the project root (rag_pipeline/)
docker compose up --build
```

| Service | URL |
|---|---|
| Web app | http://localhost:8000 |
| ChromaDB (direct) | http://localhost:9193 |

To run in the background:
```bash
docker compose up --build -d
```

To stop:
```bash
docker compose down
```

---

## First-Time Setup

### 1. Log in as admin

| Field | Value |
|---|---|
| Username | `admin` |
| Password | `admin123` |

### 2. New user flow

1. **Sign up** — Create an account (username, email, password)
2. **Wait for approval** — An admin must approve the account before access is granted
3. **RAG configuration** — Set your API keys and ChromaDB connection details (all fields have working defaults for the Docker setup)
4. **Select or create a collection** — Pick an existing ChromaDB collection or name a new one
5. **Upload documents** *(new collections only)* — Choose an upload type and drop your files
6. **Chat** — Ask questions; answers are retrieved from your documents

### 3. Approving users (admin)

Navigate to **Admin panel** (link in the nav bar) → click **Approve** next to a pending user.

---

## RAG Configuration Reference

These are set per-user in the **Settings** page (Step 1 of the setup flow or via the nav bar).

| Field | Default | Description |
|---|---|---|
| LLM Model | `openrouter/auto` | Any model slug from your API provider |
| OpenRouter API Key | — | Used for both embeddings and LLM calls |
| API Base URL | `https://openrouter.ai/api/v1` | OpenAI-compatible endpoint |
| ChromaDB Host | `chromadb` | Docker service name or IP |
| ChromaDB Port | `8000` | Internal port (Docker) or `9193` (host) |
| ChromaDB API Key | — | Leave blank if auth is disabled |
| Chunk Size | `1500` | Token size for document chunks |
| Chunk Overlap | `300` | Overlap between consecutive chunks |
| Batch Size | `800` | Documents per ChromaDB upsert batch |
| Score Threshold | `0.4` | Minimum similarity score for retrieval (0–1) |

---

## Upload Types

| Type | Accepts | Notes |
|---|---|---|
| **Source Code** | `.py`, `.js`, `.ts`, `.go`, `.java`, `.cpp`, `.rs`, `.sql`, `.md`, `.yml`, `.json`, and 20+ more | Language-aware chunking per file type |
| **PDF Directory** | `.pdf` files | Multiple files or a `.zip` of PDFs |
| **WhatsApp** | Single `.txt` chat export | Exported from WhatsApp → Export Chat |

> **Tip:** To upload a folder, zip it first and drop the `.zip` file into the upload area.

---

## 💡 Recommended: Self-Hosted ChromaDB UI

Looking for a full-featured dashboard to manage your ChromaDB instance? Check out **[ChromaDB UI](https://gitea.farazakhtar.in/frzkhtr/cromadb)** — a self-hosted web interface that pairs perfectly with this RAG pipeline.

**Why use it?**

- 📊 **Real-time dashboard** — Monitor vector counts, operation metrics, and query latency at a glance
- 📂 **Collection browser** — Create, browse, and query collections from a clean UI
- 🔑 **API key management** — Issue read-only or full-access API keys (`cc-…` format) with one click
- 👥 **User management** — Self-service signup with admin approval flow and role-based access control
- 🔌 **Drop-in compatible** — Proxies the standard ChromaDB v2 HTTP API, so the Python `chromadb` client works out of the box

**Quick start:**

```bash
# Pull and run the pre-built stack
docker compose -f compose.yml up -d
```

Then point this RAG pipeline's ChromaDB settings to port `9193` and set your API key — you'll get authenticated access, usage metrics, and a visual management layer on top of your vector store.
