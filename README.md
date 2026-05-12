# CityAssist — Municipal Knowledge Assistant

A RAG-based knowledge retrieval system built for municipal government staff. Answers policy questions with verified source citations from official city documents.

**Live Demo:** [cityassist-uyqwzucaw9urenkvwjzehz.streamlit.app](https://cityassist-uyqwzucaw9urenkvwjzehz.streamlit.app/)

---

## Overview

CityAssist enables city employees to query official policy documents using natural language. The system retrieves relevant document sections using semantic search and generates grounded answers with mandatory source citations.

### Key Capabilities

- **Semantic Document Search** — Understands meaning, not just keywords
- **Source-Cited Answers** — Every response includes document name and section
- **Multi-Department Coverage** — IT, HR, Permits & Public Works policies indexed
- **Governance Controls** — Refuses to answer outside documented information
- **Real-Time Streaming** — Responses stream word-by-word for immediate feedback

---

## Architecture

```
User Question
     │
     ▼
┌─────────────────┐
│  Semantic Search │  ← sentence-transformers (all-MiniLM-L6-v2)
│  (FAISS Index)   │  ← Local vector similarity search
└────────┬────────┘
         │ Top-K relevant chunks
         ▼
┌─────────────────┐
│  LLM Generation  │  ← Groq API (Llama 3.3 70B)
│  + System Prompt  │  ← Constrained to document context only
└────────┬────────┘
         │
         ▼
   Grounded Answer + Source Citation
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Index | FAISS (Facebook AI Similarity Search) |
| LLM | Llama 3.3 70B via Groq |
| Document Parsing | PyPDF2, custom chunking |
| Deployment | Streamlit Community Cloud |

---

## Documents Indexed

| Document | Sections | Coverage |
|----------|----------|----------|
| IT Policy | 4 sections | Software requests, passwords, VPN, device usage |
| HR Policy | 4 sections | Leave, onboarding, performance reviews, benefits |
| Permits & Public Works | 4 sections | Building permits, street repair, business licenses |

---

## Setup (Local)

```bash
git clone https://github.com/Ganateja19/CityAssist.git
cd CityAssist
pip install -r requirements.txt
streamlit run app.py
```

Add your Groq API key in the sidebar (free at [console.groq.com](https://console.groq.com)).

---

## Adding Documents

Drop `.txt` or `.pdf` files into the `/docs` folder. The system automatically indexes new documents on startup.

---

## Governance Features

- Answers sourced exclusively from indexed documents
- Mandatory source citations on every response
- Explicit refusal when information is not in documents
- RBAC-ready architecture for role-based document access
