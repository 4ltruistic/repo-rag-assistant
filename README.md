# GitHub Repo RAG Assistant

A beginner-friendly **Agentic RAG** web app built with **LangChain, LangGraph, Streamlit, ChromaDB, and Docker**.

Paste any public GitHub repository link to:
1. **Summarize the project** (purpose, tech stack, key files, how to run).
2. **Explain project pipelines** (architecture flow, entry points, file connections).
3. **Debug runtime errors** (paste a traceback and get the root cause + fix tied to actual repo files).

---

## Architecture

### Ingestion Pipeline (`app/ingestion.py`)
```text
GitHub URL ─► Validate URL ─► git clone --depth 1 ─► Filter Code & Docs
           ─► Save File Tree ─► RecursiveCharacterTextSplitter
           ─► Embed (Gemini / OpenAI / Ollama / HF) ─► Persistent ChromaDB
```

### Query Workflow (`app/graph.py` — LangGraph)
```text
START
  │
  ▼
classify_intent  (summary | pipeline | error | qa)
  │
  ▼
retrieve_context (ChromaDB similarity search filtered by repo_id + file tree)
  │
  ├──► summary  ──► generate_summary  ──► END
  ├──► pipeline ──► explain_pipeline  ──► END
  ├──► error    ──► debug_error       ──► END
  └──► qa       ──► answer_question   ──► END
```

---

## Project Structure

```text
repo-rag-assistant/
├── streamlit_app.py     # Streamlit web UI
├── app/
│   ├── __init__.py
│   ├── config.py        # Env config + LLM & embedding model factories
│   ├── ingestion.py     # Repo cloning, filtering, chunking, ChromaDB indexing
│   └── graph.py         # LangGraph state, nodes, and conditional routing
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Quick Start (Without Docker)

Make sure **Python 3.11+** and **Git** are installed.

```powershell
python -m venv venv
venv\Scripts\activate      # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

copy .env.example .env     # Mac/Linux: cp .env.example .env
# Edit .env with your provider & API key (default: PROVIDER=gemini)

streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

---

## Quick Start (With Docker)

```powershell
copy .env.example .env     # Mac/Linux: cp .env.example .env
# Edit .env with your API key
docker compose up --build
```

Open **http://localhost:8501** in your browser. Indexed vectors and file trees are persisted in `./data`.
