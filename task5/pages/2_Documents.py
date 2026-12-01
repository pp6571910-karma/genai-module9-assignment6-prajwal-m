import io
import re
from datetime import datetime

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Documents — Task 5", page_icon="📄", layout="wide")
st.title("2. Document Manager")

for key, default in [
    ("messages", []),
    ("vectorstore", None),
    ("doc_registry", []),
    ("query_count", 0),
    ("token_usage", []),
    ("indexed_docs_store", {}),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def extract_text_and_pages(file_name: str, raw_bytes: bytes) -> tuple[str, int]:
    if file_name.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = len(reader.pages)
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
            return text, max(1, pages)
        except Exception:
            pass
    text = raw_bytes.decode("utf-8", errors="ignore")
    est_pages = max(1, (len(text) // 1500) + 1)
    return text, est_pages


def split_chunks(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        part = cleaned[start : start + chunk_size].strip()
        if part:
            chunks.append(part)
        start += step
    return chunks


def rebuild_in_memory_vectorstore():
    all_texts = []
    all_metas = []
    for doc_name, info in st.session_state.indexed_docs_store.items():
        for idx, ch in enumerate(info.get("chunks", [])):
            all_texts.append(ch)
            all_metas.append({"source": doc_name, "chunk_index": idx})

    if not all_texts:
        st.session_state.vectorstore = None
        return

    try:
        import chromadb

        client = chromadb.Client()
        collection = client.get_or_create_collection(name="task5_rag_memory")
        st.session_state.vectorstore = {"client": client, "collection": collection, "count": len(all_texts)}
    except Exception:
        st.session_state.vectorstore = {"count": len(all_texts)}


uploaded = st.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)

if uploaded:
    progress = st.progress(0)
    total = len(uploaded)
    for i, up in enumerate(uploaded, start=1):
        text, pages = extract_text_and_pages(up.name, up.getvalue())
        chunks = split_chunks(text)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.indexed_docs_store[up.name] = {
            "text": text,
            "pages": pages,
            "chunks": chunks,
            "uploaded_at": now_str,
        }
        st.session_state.doc_registry = [
            d for d in st.session_state.doc_registry if d["Name"] != up.name
        ]
        st.session_state.doc_registry.append(
            {
                "Name": up.name,
                "Pages": pages,
                "Chunks": len(chunks),
                "Uploaded At": now_str,
            }
        )
        progress.progress(int((i / total) * 100))
    rebuild_in_memory_vectorstore()
    st.success(f"Indexed {total} document(s) in memory.")

if st.button("Re-index all documents"):
    bar = st.progress(0)
    docs_list = list(st.session_state.indexed_docs_store.items())
    if not docs_list:
        st.info("No documents stored to re-index.")
    else:
        for idx, (name, info) in enumerate(docs_list, start=1):
            chunks = split_chunks(info.get("text", ""))
            st.session_state.indexed_docs_store[name]["chunks"] = chunks
            for row in st.session_state.doc_registry:
                if row["Name"] == name:
                    row["Chunks"] = len(chunks)
            bar.progress(int((idx / len(docs_list)) * 100))
        rebuild_in_memory_vectorstore()
        st.success("Re-indexed all documents from scratch.")

st.markdown("### Indexed Documents")
if st.session_state.doc_registry:
    st.dataframe(pd.DataFrame(st.session_state.doc_registry), use_container_width=True)
    for doc in list(st.session_state.doc_registry):
        doc_name = doc["Name"]
        if st.button(f"Remove {doc_name}", key=f"remove_{doc_name}"):
            st.session_state.indexed_docs_store.pop(doc_name, None)
            st.session_state.doc_registry = [
                d for d in st.session_state.doc_registry if d["Name"] != doc_name
            ]
            rebuild_in_memory_vectorstore()
            st.rerun()
else:
    st.info("No documents indexed yet. Upload PDF or TXT files above.")
