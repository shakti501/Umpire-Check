"""Streamlit web UI for Umpire Check (Hybrid RAG over MCC Laws of Cricket).

Run from your Umpire_Check folder after running build_index.py once:
    streamlit run app.py
"""

from pathlib import Path
import json
import math
import os
import re

import faiss
import numpy as np
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "cricket_laws.pdf"
INDEX_PATH = BASE_DIR / "cricket.index"
CHUNKS_PATH = BASE_DIR / "chunks.json"
ENV_PATH = BASE_DIR / ".env"

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MODEL_OPTIONS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
HIGHLIGHT_COLOR = (1.0, 0.92, 0.25)

st.set_page_config(
    page_title="Umpire Check",
    page_icon="🏏",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading rulebook index and embedding model...")
def load_assets():
    data = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    chunks: list[str] = data["chunks"]
    chunk_pages: list[int] = data["chunk_pages"]
    model_name: str = data.get("embedding_model", DEFAULT_EMBEDDING_MODEL)

    index = faiss.read_index(str(INDEX_PATH))
    embedding_model = SentenceTransformer(model_name)
    chunk_words = [set(re.findall(r"[a-z0-9]+", c.lower())) for c in chunks]

    return index, chunks, chunk_pages, chunk_words, embedding_model, data


@st.cache_resource(show_spinner=False)
def load_pdf_file(pdf_path_str: str, mtime: float) -> tuple[bytes, int]:
    """Read raw PDF bytes once (keyed by mtime so file updates reload cleanly)."""
    pdf_bytes = Path(pdf_path_str).read_bytes()
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = len(doc)
    return pdf_bytes, total_pages


@st.cache_data(show_spinner=False, max_entries=64)
def render_pdf_page(
    page_num: int,
    highlight_texts: tuple[str, ...],
    zoom: float,
    pdf_path_str: str,
    pdf_mtime: float,
) -> tuple[bytes, int]:
    """Render one exact PDF page to PNG bytes, optionally highlighting chunks.

    Returns (png_bytes, highlight_line_count).
    """
    pdf_bytes, total_pages = load_pdf_file(pdf_path_str, pdf_mtime)
    safe_page = max(1, min(page_num, total_pages))
    highlighted_lines = 0

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[safe_page - 1]

        if highlight_texts:
            seen_lines: set[str] = set()
            for chunk_text in highlight_texts:
                for raw_line in chunk_text.splitlines():
                    line = " ".join(raw_line.split())
                    if len(line) < 18 or len(line.split()) < 3:
                        continue
                    if line in seen_lines:
                        continue
                    seen_lines.add(line)

                    quads = page.search_for(line, quads=True)
                    if 1 <= len(quads) <= 4:
                        annot = page.add_highlight_annot(quads)
                        annot.set_colors(stroke=HIGHLIGHT_COLOR)
                        annot.set_opacity(0.42)
                        annot.update()
                        highlighted_lines += 1

        pixmap = page.get_pixmap(
            matrix=pymupdf.Matrix(zoom, zoom),
            annots=True,
            alpha=False,
        )
        png_bytes = pixmap.tobytes("png")

    return png_bytes, highlighted_lines


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=20000,
            retry_options=types.HttpRetryOptions(attempts=2),
        ),
    )


def hybrid_search(
    query: str,
    index: faiss.Index,
    chunks: list[str],
    chunk_pages: list[int],
    chunk_words: list[set[str]],
    embedding_model: SentenceTransformer,
    k: int = 5,
    sem_weight: float = 0.5,
) -> list[dict]:
    query_embedding = embedding_model.encode([query], normalize_embeddings=True)
    query_embedding = np.asarray(query_embedding, dtype="float32")

    # 1. Semantic scores from FAISS (squared L2 on normalized vectors -> cosine similarity)
    all_distances, all_indices = index.search(query_embedding, len(chunks))
    sem_scores = {
        int(idx): 1.0 - float(dist) / 2.0
        for dist, idx in zip(all_distances[0], all_indices[0])
        if idx != -1
    }

    # 2. Rare-word keyword scores (IDF weighting)
    query_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    word_idf: dict[str, float] = {}
    for w in query_words:
        doc_count = sum(1 for cw in chunk_words if w in cw)
        if doc_count > 0:
            word_idf[w] = math.log(len(chunks) / doc_count)

    total_idf = sum(word_idf.values())
    kw_weight = 1.0 - sem_weight

    # 3. Blend semantic + keyword rarity and rank all chunks
    ranked = []
    for idx in range(len(chunks)):
        matched = [w for w in word_idf if w in chunk_words[idx]]
        kw_score = (
            sum(word_idf[w] for w in matched) / total_idf if total_idf > 0 else 0.0
        )
        sem = sem_scores.get(idx, 0.0)
        hybrid = sem_weight * sem + kw_weight * kw_score
        top_words = sorted(matched, key=lambda w: word_idf[w], reverse=True)[:5]
        ranked.append(
            {
                "idx": idx,
                "page": chunk_pages[idx],
                "text": chunks[idx],
                "hybrid": hybrid,
                "sem": sem,
                "kw": kw_score,
                "matched_words": top_words,
            }
        )

    ranked.sort(key=lambda item: item["hybrid"], reverse=True)
    return ranked[:k]


def build_prompt(query: str, results: list[dict]) -> str:
    context = "\n\n".join(
        f"[Page {item['page']}]\n{item['text']}" for item in results
    )
    return f"""Answer the user's cricket rules question naturally and clearly using ONLY the rulebook context below.
Include the Law number and Page number in your answer.
If the context does not contain enough information to answer, simply say you could not find that in the provided rulebook context.

Context:
{context}

Question:
{query}

Answer:"""


def set_pdf_page(page_num: int, total_pages: int) -> None:
    st.session_state["pdf_page"] = max(1, min(int(page_num), total_pages))


def step_pdf_page(delta: int, total_pages: int) -> None:
    current = int(st.session_state.get("pdf_page", 1))
    st.session_state["pdf_page"] = max(1, min(current + delta, total_pages))


# --- Header ---
st.title("Umpire Check")
st.caption(
    "Grounded Hybrid RAG over the MCC Laws of Cricket (2017 Code, 3rd Edition - 2022)"
)

# --- Guard checks before loading heavy assets ---
if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
    st.error(
        "Search index files (`cricket.index` and `chunks.json`) were not found in "
        f"`{BASE_DIR}`.\n\nRun `python build_index.py` once from that folder, then refresh this page."
    )
    st.stop()

load_dotenv(dotenv_path=ENV_PATH)
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error(
        f"`GEMINI_API_KEY` was not found. Make sure `.env` exists in `{BASE_DIR}` "
        "with a line like `GEMINI_API_KEY=your_api_key_here`."
    )
    st.stop()

index, chunks, chunk_pages, chunk_words, embedding_model, meta = load_assets()
client = get_gemini_client(api_key)

pdf_available = PDF_PATH.exists()
pdf_mtime = PDF_PATH.stat().st_mtime if pdf_available else 0.0
pdf_bytes = b""
total_pages = 0
if pdf_available:
    pdf_bytes, total_pages = load_pdf_file(str(PDF_PATH), pdf_mtime)

# --- Sidebar settings (useful for live demos) ---
with st.sidebar:
    st.header("Retrieval Settings")
    model_name = st.selectbox("Gemini model", MODEL_OPTIONS, index=0)
    k = st.slider("Top chunks (k)", min_value=2, max_value=10, value=5)
    sem_weight = st.slider(
        "Semantic vs. Keyword weight",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="0.5 = 50% FAISS meaning + 50% IDF keyword rarity. Set to 1.0 to see pure vector search.",
    )
    st.divider()
    st.header("PDF Viewer")
    highlight_enabled = st.toggle(
        "Highlight retrieved passage",
        value=True,
        help="Draws translucent yellow highlights directly onto the rendered PDF page for retrieved chunks on that page.",
    )
    zoom = st.select_slider(
        "Page sharpness",
        options=[1.5, 2.0, 2.5],
        value=2.0,
        format_func=lambda v: f"{v:.1f}x",
    )
    st.caption(
        f"Index: {index.ntotal} chunks | size={meta.get('chunk_size', '?')}, "
        f"overlap={meta.get('overlap', '?')} | {meta.get('embedding_model', DEFAULT_EMBEDDING_MODEL)}"
    )

# --- Initialize PDF page state before rendering widgets ---
if "pdf_page" not in st.session_state:
    st.session_state["pdf_page"] = 1
if pdf_available and total_pages > 0:
    st.session_state["pdf_page"] = max(1, min(int(st.session_state["pdf_page"]), total_pages))

# --- Main side-by-side workspace ---
col_qa, col_pdf = st.columns([1.05, 1.0], gap="large")

with col_qa:
    with st.form("query_form", clear_on_submit=False):
        query = st.text_input(
            "Ask a cricket rule question",
            placeholder="e.g., can a batter be given out LBW if the ball pitches outside leg stump?",
        )
        submitted = st.form_submit_button("Ask Umpire", type="primary", width="stretch")

    st.caption(
        "Try: *how many balls in an over* · *can the bowler run out the non-striker before releasing the ball?* · "
        "*can a batter be given out LBW if the ball pitches outside leg stump?* · *how many bowlers can bowl in a super over?*"
    )

    if submitted:
        clean_query = query.strip()
        if not clean_query:
            st.warning("Enter a cricket rule question first.")
        else:
            with st.spinner("Searching Laws of Cricket and checking rulebook context..."):
                results = hybrid_search(
                    query=clean_query,
                    index=index,
                    chunks=chunks,
                    chunk_pages=chunk_pages,
                    chunk_words=chunk_words,
                    embedding_model=embedding_model,
                    k=k,
                    sem_weight=sem_weight,
                )
                prompt = build_prompt(clean_query, results)
                pages_used = sorted({item["page"] for item in results})

                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(temperature=0.0),
                    )
                    answer_text = response.text or "No response text returned."
                    error_text = None
                except Exception as exc:
                    answer_text = None
                    error_text = str(exc)

            st.session_state["last_result"] = {
                "query": clean_query,
                "answer": answer_text,
                "error": error_text,
                "pages": pages_used,
                "results": results,
                "prompt": prompt,
                "model": model_name,
                "sem_weight": sem_weight,
            }
            if pdf_available and results:
                set_pdf_page(results[0]["page"], total_pages)

    last = st.session_state.get("last_result")
    if last:
        st.subheader("Answer")
        if last["error"]:
            st.error(
                f"Gemini API call failed ({last['model']}): {last['error']}\n\n"
                "If this is a temporary 503 demand spike, try again or pick another model in the sidebar."
            )
        else:
            st.write(last["answer"])
            st.caption(
                f"Model: `{last['model']}`  |  "
                f"Blend: {int(last['sem_weight'] * 100)}% Meaning / {int((1 - last['sem_weight']) * 100)}% Keyword"
            )

        if pdf_available and last["pages"]:
            # Order jump buttons by highest-ranked occurrence first
            seen_pages: list[int] = []
            for item in last["results"]:
                if item["page"] not in seen_pages:
                    seen_pages.append(item["page"])

            st.caption("Jump to retrieved rulebook page:")
            btn_cols = st.columns(min(len(seen_pages), 5))
            active_page = int(st.session_state["pdf_page"])
            for i, p_num in enumerate(seen_pages):
                col = btn_cols[i % len(btn_cols)]
                label = f"Page {p_num}" + (" (Top)" if i == 0 else "")
                col.button(
                    label,
                    key=f"source_jump_{p_num}",
                    type="primary" if p_num == active_page else "secondary",
                    on_click=set_pdf_page,
                    args=(p_num, total_pages),
                    width="stretch",
                )

        with st.expander("View retrieved chunks & hybrid scores"):
            for rank, item in enumerate(last["results"], start=1):
                head_col, jump_col = st.columns([3, 1])
                head_col.markdown(
                    f"**Rank {rank} — Page {item['page']}** | "
                    f"Hybrid: `{item['hybrid']:.3f}` "
                    f"(Meaning: `{item['sem']:.3f}`, Keyword: `{item['kw']:.3f}`)"
                )
                if pdf_available:
                    jump_col.button(
                        f"Open p.{item['page']}",
                        key=f"chunk_jump_{rank}_{item['idx']}",
                        on_click=set_pdf_page,
                        args=(item["page"], total_pages),
                        width="stretch",
                    )
                words = ", ".join(item["matched_words"]) if item["matched_words"] else "none"
                st.caption(f"Top matched words: {words}")
                st.text(item["text"])
                if rank < len(last["results"]):
                    st.divider()

        with st.expander("Inspect exact prompt sent to Gemini"):
            st.code(last["prompt"], language="text")

with col_pdf:
    st.subheader("Rulebook PDF Viewer")

    if not pdf_available:
        st.warning(
            f"`{PDF_PATH.name}` was not found in `{BASE_DIR}`. "
            "Place `cricket_laws.pdf` in that folder to view the exact rulebook pages here."
        )
    else:
        current_page = int(st.session_state["pdf_page"])

        nav_prev, nav_input, nav_total, nav_next = st.columns([1, 1.3, 0.9, 1], vertical_alignment="bottom")
        nav_prev.button(
            "← Prev",
            on_click=step_pdf_page,
            args=(-1, total_pages),
            disabled=current_page <= 1,
            width="stretch",
        )
        nav_input.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            step=1,
            key="pdf_page",
            label_visibility="collapsed",
        )
        nav_total.markdown(
            f"<div style='padding-bottom: 0.45rem; opacity: 0.75;'>of {total_pages}</div>",
            unsafe_allow_html=True,
        )
        nav_next.button(
            "Next →",
            on_click=step_pdf_page,
            args=(1, total_pages),
            disabled=current_page >= total_pages,
            width="stretch",
        )

        # Re-read in case number_input changed during this rerun
        current_page = int(st.session_state["pdf_page"])

        page_chunks: list[str] = []
        if last:
            for item in last["results"]:
                if item["page"] == current_page and item["text"] not in page_chunks:
                    page_chunks.append(item["text"])

        highlight_tuple = tuple(page_chunks) if (highlight_enabled and page_chunks) else ()

        png_bytes, matched_lines = render_pdf_page(
            page_num=current_page,
            highlight_texts=highlight_tuple,
            zoom=zoom,
            pdf_path_str=str(PDF_PATH),
            pdf_mtime=pdf_mtime,
        )

        info_col, dl_col = st.columns([2.2, 1], vertical_alignment="center")
        if page_chunks and highlight_enabled:
            info_col.caption(
                f"Page {current_page} of {total_pages} · "
                f"{len(page_chunks)} retrieved chunk(s) ({matched_lines} lines highlighted)"
            )
        elif page_chunks:
            info_col.caption(
                f"Page {current_page} of {total_pages} · "
                f"{len(page_chunks)} retrieved chunk(s) (highlights off)"
            )
        else:
            info_col.caption(f"Page {current_page} of {total_pages} · Browsing rulebook")

        dl_col.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name=PDF_PATH.name,
            mime="application/pdf",
            width="stretch",
        )

        with st.container(border=True):
            st.image(png_bytes, width="stretch")