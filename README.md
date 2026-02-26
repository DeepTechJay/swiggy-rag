# 🍊 Swiggy Annual Report RAG — AI Q&A System

A production-ready **Retrieval-Augmented Generation (RAG)** application that answers questions about the **Swiggy Annual Report FY 2023-24**, strictly grounded in document content — no hallucination.

---

## 📌 Source Document

| Field | Details |
|-------|---------|
| **Document** | Swiggy Annual Report FY 2023-24 |
| **Source URL** | [https://www.swiggy.com/investor-relations](https://www.swiggy.com/investor-relations) |
| **Format** | PDF — 170 pages |
| **Coverage** | Corporate info, Board's Report, Standalone & Consolidated Financial Statements, Auditor's Reports |

---

## 🏗️ Architecture

```
User Question
      │
      ▼
┌─────────────────────────────┐
│    Gradio / CLI Interface   │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│     Query Embedding         │  ← same model used during indexing
│  (HuggingFace / OpenAI)     │
└─────────────┬───────────────┘
              │  semantic search
              ▼
┌─────────────────────────────┐
│    Vector Store (FAISS)     │  ← top-K similar chunks retrieved
│    or ChromaDB              │
└─────────────┬───────────────┘
              │  retrieved chunks
              ▼
┌─────────────────────────────┐
│   Prompt Builder            │  ← strict grounding prompt
│   (no external knowledge)  │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   LLM (OpenAI / Gemini /    │
│         Groq)               │
└─────────────┬───────────────┘
              │
              ▼
        Final Answer
    + Supporting Context
```

---

## 📁 Project Structure

```
swiggy-rag/
├── data/
│   └── Annual-Report-FY-2023-24.pdf   ← place PDF here
├── src/
│   ├── config.py                       ← centralised config
│   ├── document_processor.py           ← PDF loading, cleaning, chunking
│   ├── embeddings.py                   ← embedding model factory
│   ├── vector_store.py                 ← FAISS / ChromaDB build & load
│   ├── llm.py                          ← LLM factory (OpenAI/Gemini/Groq)
│   └── rag_chain.py                    ← RAG chain & query function
├── tests/
│   └── test_rag.py                     ← unit tests (pytest)
├── vectorstore/                        ← auto-created after build_index.py
│   └── faiss_index/
├── app.py                              ← Gradio web UI
├── cli.py                              ← CLI interface
├── build_index.py                      ← one-time indexing script
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### Step 1 — Clone the repository
```bash
git clone https://github.com/<your-username>/swiggy-rag.git
cd swiggy-rag
```

### Step 2 — Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Linux / Mac
venv\Scripts\activate         # Windows
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Configure environment
```bash
cp .env.example .env
```
Open `.env` and set your API key(s):

```env
# Minimum required (choose one LLM provider):

# Option A — OpenAI  (recommended)
OPENAI_API_KEY=sk-...
LLM_PROVIDER=openai

# Option B — Google Gemini (free tier)
GOOGLE_API_KEY=AIza...
LLM_PROVIDER=gemini

# Option C — Groq (fast, free tier)
GROQ_API_KEY=gsk_...
LLM_PROVIDER=groq

# Embeddings (no API key needed for huggingface)
EMBEDDING_PROVIDER=huggingface   # or "openai"

# Vector Store
VECTOR_STORE=faiss               # or "chroma"
```

### Step 5 — Add the PDF
```bash
# Place the Swiggy Annual Report in the data/ directory:
cp /path/to/Annual-Report-FY-2023-24.pdf data/
```

### Step 6 — Build the vector index (one-time)
```bash
python build_index.py
```

Expected output:
```
[1/3] Processing PDF …    → 312 chunks ready
[2/3] Loading embedding model …
[3/3] Building vector store …
✅  Index built successfully in 48.3s
```

---

## 🚀 Running the Application

### Option A — Gradio Web UI (recommended)
```bash
python app.py
```
Open your browser at: **http://localhost:7860**

### Option B — Command Line Interface
```bash
python cli.py
```

---

## 💡 Example Questions & Answers

| Question | Expected Answer Source |
|----------|----------------------|
| What was Swiggy's total revenue in FY 2023-24? | Page 6 — Financial Highlights |
| Who are the board of directors? | Page 3 — Corporate Information |
| What is Swiggy's net loss for the year? | Page 6 — Financial Highlights |
| What is Swiggy Instamart? | Board's Report section |
| What is the auditor's opinion? | Pages 30–42 — Auditor's Report |
| What was Swiggy's CSR expenditure? | Board's Report — CSR section |
| Who is the MD and CEO of Swiggy? | Page 3 |
| What dividend was declared? | Board's Report |
| What are the key risk factors? | Board's Report — Risk section |
| What is the employee headcount? | Board's Report |

---

## 🔬 Technical Details

### Document Processing
- **Loader**: `pdfplumber` (handles text + tables)
- **Cleaning**: Unicode normalisation, ligature fixing, blank-line collapse, page-number stripping
- **Chunking**: `RecursiveCharacterTextSplitter` with:
  - chunk_size = 1000 characters
  - chunk_overlap = 200 characters
  - separators: `["\n\n", "\n", ". ", " ", ""]`
- **Metadata per chunk**: `source`, `page_number`, `total_pages`, `has_tables`, `char_count`, `chunk_index`

### Embeddings
| Provider | Model | Dimensions | Notes |
|----------|-------|-----------|-------|
| HuggingFace (default) | `all-MiniLM-L6-v2` | 384 | Free, runs locally |
| OpenAI | `text-embedding-3-small` | 1536 | Requires API key |

### Vector Store
| Option | Backend | Persistence |
|--------|---------|------------|
| FAISS (default) | Meta FAISS | Local file (`vectorstore/faiss_index/`) |
| ChromaDB | ChromaDB | Local file (`vectorstore/chroma_db/`) |

### LLM
| Provider | Model | Notes |
|----------|-------|-------|
| OpenAI | gpt-4o-mini | Best quality |
| Gemini | gemini-1.5-flash | Free tier available |
| Groq | llama3-8b-8192 | Fastest, free tier |

### Anti-Hallucination Prompt
The system prompt explicitly instructs the LLM to:
1. Answer **only** from retrieved context
2. Cite page numbers
3. Say "I cannot find information…" if not in context
4. Never use external knowledge

---

## 🧪 Running Tests
```bash
pytest tests/ -v
```

---

## 🙋 FAQ

**Q: Can I use this without an OpenAI key?**  
A: Yes! Use `EMBEDDING_PROVIDER=huggingface` (default) and `LLM_PROVIDER=gemini` or `LLM_PROVIDER=groq` — both have free tiers.

**Q: How long does build_index.py take?**  
A: ~1–2 minutes with HuggingFace embeddings on CPU.

**Q: Can I switch between FAISS and ChromaDB?**  
A: Yes, change `VECTOR_STORE` in `.env` and re-run `build_index.py`.

**Q: Will it answer questions not in the report?**  
A: No. The system will respond: *"I cannot find information about this in the Swiggy Annual Report FY 2023-24."*

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `langchain` | RAG orchestration |
| `langchain-community` | Vector store integrations |
| `langchain-openai` | OpenAI LLM & embeddings |
| `langchain-huggingface` | HuggingFace embeddings |
| `pdfplumber` | PDF text & table extraction |
| `faiss-cpu` | Vector similarity search |
| `sentence-transformers` | Local embedding model |
| `gradio` | Web UI |
| `openai` | OpenAI API client |
| `python-dotenv` | Environment management |
| `colorama` | CLI colours |

---

## 📄 License

This project is submitted as part of an ML internship assignment. The Swiggy Annual Report is the intellectual property of Bundl Technologies Pvt. Ltd. (Swiggy).
