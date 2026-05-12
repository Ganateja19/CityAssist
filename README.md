# 🏛️ CityAssist — Municipal Knowledge Assistant

**AI-powered chatbot that helps city staff find answers from official city documents instantly.**

Every answer is grounded in official documents with source citations — nothing is made up.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-FF4B4B?logo=streamlit&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?logo=openai&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- **Semantic Search** — Finds relevant information using AI embeddings, not just keywords
- **Source Citations** — Every answer shows exactly which document and section it came from
- **Document Support** — Automatically loads `.txt` and `.pdf` files from the `/docs` folder
- **Governance Built-In** — Answers only from official documents, never makes things up
- **Professional UI** — Clean, government-appropriate design ready for production
- **RBAC-Ready** — Architecture supports role-based access control

---

## 🚀 Quick Start

### Step 1 — Install Requirements

```bash
pip install -r requirements.txt
```

### Step 2 — Add Your API Key

Open `app.py` and paste your OpenAI API key on line 17:

```python
OPENAI_API_KEY = "sk-your-key-here"
```

Or enter it directly in the sidebar when the app launches.

### Step 3 — Run the App

```bash
streamlit run app.py
```

### Step 4 — Open Browser

Navigate to **http://localhost:8501** in your web browser.

---

## 📁 Project Structure

```
CityAssist/
├── app.py                  # Main application (single file)
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── docs/                   # City documents folder
    ├── it_policy.txt       # IT Policy Document
    ├── hr_policy.txt       # HR Policy Document
    └── permits_public_works.txt  # Permits & Public Works Policy
```

---

## 📄 Included Documents

| Document | Topics Covered |
|----------|---------------|
| **IT Policy** | Software requests, password requirements, VPN/remote access, device usage |
| **HR Policy** | Leave requests, onboarding, performance reviews, benefits enrollment |
| **Permits & Public Works** | Building permits, pothole repair, business licenses, service timelines |

---

## 💬 Example Questions

- "How do I request new software?"
- "How do I report a pothole?"
- "What is the password policy?"
- "How do I apply for a building permit?"
- "How do I submit a leave request?"

---

## 🛡️ Governance Features

| Feature | Description |
|---------|-------------|
| **Source Citations** | Every answer cites the exact document and section |
| **Grounded Answers** | AI only uses information from uploaded documents |
| **No Hallucination** | If the answer isn't in the documents, it says so |
| **Transparency** | Users can expand and view the raw source text |
| **RBAC-Ready** | Architecture supports role-based access control |

---

## 🔧 Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Web UI | Streamlit | Browser-based chat interface |
| LLM | OpenAI GPT-4o-mini | Answer generation |
| Embeddings | sentence-transformers | Local semantic search (free) |
| Vector Store | FAISS | Lightweight similarity search |
| PDF Support | PyPDF2 | Read PDF documents |

---

## 📝 Adding Your Own Documents

1. Place `.txt` or `.pdf` files in the `/docs` folder
2. Restart the app — documents are indexed automatically on startup
3. The app will chunk, embed, and index all documents for semantic search

---

## ⚙️ Configuration

You can adjust these settings at the top of `app.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `CHUNK_SIZE` | 600 | Characters per document chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between chunks |
| `TOP_K` | 3 | Number of chunks retrieved per query |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Sentence-transformers model |

---

## 📋 Requirements

- Python 3.9 or higher
- OpenAI API key ([get one here](https://platform.openai.com/api-keys))
- ~500MB disk space (for the embedding model, downloaded once)
- Internet connection (for OpenAI API calls)

---

*Built for municipal government use — CityAssist v1.0*
