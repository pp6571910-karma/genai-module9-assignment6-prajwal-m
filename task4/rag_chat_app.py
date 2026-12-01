import io
import json
import os
import re
import urllib.request
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_MODEL = "gpt-4o-mini"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_DOCS_DIR = Path(__file__).resolve().parent / "docs"


def get_openai_api_key() -> str:
    if "OPENAI_API_KEY" in os.environ and os.environ["OPENAI_API_KEY"].strip():
        return os.environ["OPENAI_API_KEY"].strip()
    try:
        if "OPENAI_API_KEY" in st.secrets and str(st.secrets["OPENAI_API_KEY"]).strip():
            return str(st.secrets["OPENAI_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        pass

    try:
        import fitz

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        return "\n".join(page.get_text() for page in doc)
    except Exception as exc:
        return f"[PDF text extraction unavailable: {exc}]"


def load_file_text(file_name: str, file_bytes: bytes) -> str:
    ext = Path(file_name).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    return file_bytes.decode("utf-8", errors="ignore")


def chunk_text(text: str, source: str, chunk_size: int = 450, overlap: int = 80) -> list[dict]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(
                {
                    "id": f"{source}#chunk{idx}",
                    "source": source,
                    "chunk_index": idx,
                    "text": piece,
                }
            )
            idx += 1
        start += step
    return chunks


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))


def retrieve_top_chunks(query: str, chunks: list[dict], top_k: int = 3) -> list[tuple[dict, float]]:
    q_tokens = tokenize(query)
    scored = []
    for ch in chunks:
        c_tokens = tokenize(ch["text"])
        if not q_tokens:
            score = 0.0
        else:
            overlap = len(q_tokens & c_tokens)
            score = overlap / (len(q_tokens) ** 0.5)
        scored.append((ch, round(score, 4)))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def call_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response", "")).strip()


def generate_grounded_answer(query: str, retrieved: list[tuple[dict, float]], api_key: str) -> tuple[str, str]:
    if not retrieved:
        return "No relevant context chunks were found in the loaded documents.", "None"

    context_blocks = "\n\n".join(
        f"[{ch['source']} - Chunk {ch['chunk_index']}]\n{ch['text']}" for ch, _ in retrieved
    )
    prompt = (
        "Answer the user's question strictly using ONLY the provided context chunks. "
        "If the context does not contain the answer, say you don't know based on the provided documents. "
        "Include source names in parentheses where helpful.\n\n"
        f"Context:\n{context_blocks}\n\n"
        f"Question: {query}\nAnswer:"
    )

    if api_key:
        try:
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}],
            )
            ans = (resp.choices[0].message.content or "").strip()
            if ans:
                return ans, f"OpenAI ({OPENAI_MODEL})"
        except Exception:
            pass

    try:
        ans = call_ollama(prompt)
        if ans:
            return ans, f"Ollama ({OLLAMA_MODEL})"
    except Exception:
        pass

    # Extractive local fallback when neither OpenAI quota nor Ollama server is reachable
    snippets = [f"- ({ch['source']}, Chunk {ch['chunk_index']}): {ch['text']}" for ch, _ in retrieved]
    fallback_ans = (
        "Based on the most relevant retrieved passages from your documents:\n"
        + "\n".join(snippets)
    )
    return fallback_ans, "Local Extractive Retriever Fallback"


st.set_page_config(page_title="RAG Document Chat Assistant", layout="wide")
st.title("RAG Document Chat Assistant (Task 4)")

if "rag_messages" not in st.session_state:
    st.session_state.rag_messages = []

with st.sidebar:
    st.header("RAG Settings")
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=6, value=3)
    chunk_size = st.slider("Chunk Size (chars)", min_value=200, max_value=1000, value=450, step=50)
    use_default_docs = st.checkbox("Include sample files from task4/docs/", value=True)
    if st.button("Clear Chat"):
        st.session_state.rag_messages = []
        st.rerun()

uploaded_files = st.file_uploader(
    "Upload documents (.pdf, .txt, .md)",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
)

all_chunks: list[dict] = []

if use_default_docs and DEFAULT_DOCS_DIR.exists():
    for doc_path in sorted(DEFAULT_DOCS_DIR.iterdir()):
        if doc_path.is_file() and doc_path.suffix.lower() in {".pdf", ".txt", ".md"}:
            content = load_file_text(doc_path.name, doc_path.read_bytes())
            all_chunks.extend(chunk_text(content, doc_path.name, chunk_size=chunk_size))

for up in uploaded_files or []:
    content = load_file_text(up.name, up.getvalue())
    all_chunks.extend(chunk_text(content, up.name, chunk_size=chunk_size))

st.info(f"Indexed chunks ready: **{len(all_chunks)}**")

for msg in st.session_state.rag_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("engine"):
            st.caption(f"Engine: {msg['engine']}")
        if msg.get("sources"):
            with st.expander("Retrieved Context & Sources"):
                for item in msg["sources"]:
                    st.markdown(f"**{item['source']}** (Chunk {item['chunk_index']}, score: {item['score']})")
                    st.write(item["text"])

user_query = st.chat_input("Ask a question about your uploaded or sample documents...")

if user_query and user_query.strip():
    q_text = user_query.strip()
    st.session_state.rag_messages.append({"role": "user", "content": q_text})
    with st.chat_message("user"):
        st.markdown(q_text)

    api_key = get_openai_api_key()
    retrieved = retrieve_top_chunks(q_text, all_chunks, top_k=top_k)
    answer, engine_used = generate_grounded_answer(q_text, retrieved, api_key)

    source_payload = [
        {
            "source": ch["source"],
            "chunk_index": ch["chunk_index"],
            "score": score,
            "text": ch["text"],
        }
        for ch, score in retrieved
    ]

    st.session_state.rag_messages.append(
        {
            "role": "assistant",
            "content": answer,
            "engine": engine_used,
            "sources": source_payload,
        }
    )

    with st.chat_message("assistant"):
        st.markdown(answer)
        st.caption(f"Engine: {engine_used}")
        with st.expander("Retrieved Context & Sources"):
            for item in source_payload:
                st.markdown(f"**{item['source']}** (Chunk {item['chunk_index']}, score: {item['score']})")
                st.write(item["text"])
