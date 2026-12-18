# Doca

Doca is a local, private, trilingual (Arabic, French, and English) assistant for university regulations at Tunisian universities. It answers only from the official documents indexed locally; when the available sources do not support an answer, it abstains and points users to the relevant university office.

## Windows quick start

1. Install Python 3.10 or newer, Node.js (including npm), and [Ollama](https://ollama.com/).
2. From the repository folder, start both services:

   ```powershell
   .\run_all.ps1
   ```

   The backend launcher creates `.venv` and installs `requirements.txt` if needed. The frontend launcher runs `npm ci` if its locked dependencies are missing. These setup commands may contact package registries; Doca's model inference and indexed document retrieval remain local. If ports 8000 or 3000 are already occupied, launch stops and identifies the listener without terminating or replacing it.
3. Open <http://127.0.0.1:3000>. The app's status panel and backend health endpoint at <http://127.0.0.1:8000/api/health> show whether local prerequisites are ready.

## Local model prerequisites

The selected text model is `qwen2.5:7b-instruct`. Start Ollama and explicitly install it on the machine before using Doca:

```powershell
ollama pull qwen2.5:7b-instruct
```

The multilingual embedding model is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Prepare its local cache explicitly while network access is available:

```powershell
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_folder='data/models')"
```

Doca does not download either model during launch or at runtime. The backend sets Hugging Face/Transformers offline mode before loading the embedding model.

## Add verified university documents

Doca ships without official regulatory documents or an index. Add only current, public, authoritative university documents (PDFs) to `data/docs/<institution>/`, and verify their provenance and suitability before indexing. Do not put personal records such as student lists, grades, or results in the corpus.

With the required local dependencies and OCR tools installed, ingest and index the PDFs:

```powershell
.\.venv\Scripts\python.exe -m src.ingest
.\.venv\Scripts\python.exe -m src.store
```

The `data/docs/` directory, embedding cache, and Chroma index are local working data and are not committed. Without PDFs and a non-empty index, Doca reports that its regulatory corpus is unavailable and will not present generated answers as sourced facts. Scanned documents may require Tesseract OCR with French and Arabic language data.

## Alternative Streamlit interface

The legacy trilingual Streamlit interface is available with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

It uses the same local model and document prerequisites.
