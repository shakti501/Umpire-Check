# Umpire Check 🏏

**Umpire Check** is a cricket-rules question-answering application built with a custom **hybrid retrieval-augmented generation (RAG)** pipeline. It searches a locally indexed copy of the *MCC Laws of Cricket* and uses a Google Gemini model to formulate answers grounded in retrieved excerpts.

> **Current implementation:** Python, Streamlit, Sentence Transformers, FAISS, PyMuPDF, and Gemini. LangChain, FastAPI, and Docker are planned future improvements; they are **not yet implemented** in this version.

## Features

- Semantic search with `all-MiniLM-L6-v2` embeddings stored in a FAISS index.
- IDF-weighted keyword matching combined with semantic similarity in a custom hybrid ranking score.
- Adjustable retrieval count (`k`) and semantic-versus-keyword weighting.
- Gemini-assisted answers based on retrieved rulebook passages.
- Retrieved excerpts, page references, ranking scores, and an inspectable prompt.
- Rulebook PDF viewer with page navigation and text highlighting (when the PDF is present).
- Offline index generation separated from the interactive application.

## Project structure

```text
Umpire-Check/
├── app.py                 # Streamlit UI and RAG question answering
├── build_index.py         # Offline PDF parsing, chunking and FAISS index build
├── Umpire_Check.ipynb     # Development notebook (outputs cleared)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

The following files are generated or provided **locally** and intentionally not committed: `cricket_laws.pdf`, `cricket.index`, `chunks.json`, and `.env`.

## Setup

Use Python 3.10 or newer and install dependencies:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Then install packages:

```bash
pip install -r requirements.txt
```

1. Obtain a copy of the applicable MCC Laws of Cricket PDF from an authorized source and save it in the project root as **`cricket_laws.pdf`**. The indexing code was developed for the *Laws of Cricket 2017 Code (3rd Edition – 2022)*, and page references are tied to that edition.
2. Copy `.env.example` to `.env` and replace the placeholder with your own Gemini API key. **Never commit `.env`.**
3. Build the local embeddings/index:

   ```bash
   python build_index.py
   ```

4. Run the application:

   ```bash
   streamlit run app.py
   ```

The first run may download the embedding model. Running the application requires network access to the Gemini API and a valid API key; model availability depends on the account and the API.

## How retrieval works

1. Extract PDF text page by page with PyMuPDF.
2. Split pages into overlapping character chunks (700 characters with 150-character overlap).
3. Embed chunks using normalized `all-MiniLM-L6-v2` embeddings and index them in FAISS with `IndexFlatL2`.
4. For an input question, calculate semantic similarity and an IDF-weighted keyword-overlap score against chunks.
5. Combine the two using a configurable weighted score, select the top passages, and construct a page-labeled prompt for Gemini.
6. Display the answer and retrieved evidence in Streamlit.

## Limitations

- This is a rules-reference assistant, not an official umpiring authority; answers should be verified against the source laws.
- Only the supplied edition of the MCC Laws is indexed. ICC playing conditions, competition-specific rules, updates, and tournament-specific regulations may differ.
- The application does not currently implement a formal benchmark, confidence threshold, or automatic citation verification.
- The LLM may still make unsupported claims or be affected by prompt injection embedded in retrieved text.
- Index building and answer generation have not been verified as part of this GitHub preparation process.

## Roadmap

- [ ] Refactor retrieval and LLM orchestration with LangChain, preserving the custom hybrid ranker.
- [ ] Add a FastAPI backend with typed request/response models.
- [ ] Connect the Streamlit frontend to FastAPI.
- [ ] Containerize the frontend and backend with Docker Compose.
- [ ] Add retrieval/answer evaluation, automated tests, security checks, and deployment guidance.

## Security and rulebook copyright

API keys must remain private. Do not upload `.env` or notebook outputs containing credentials. This repository deliberately does not redistribute the MCC lawbook PDF or its indexed/extracted contents; obtain and use source documents subject to applicable permissions.
