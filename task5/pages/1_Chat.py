import json
import re
import urllib.request
from datetime import datetime

import streamlit as st

st.set_page_config(page_title="Chat — Task 5", page_icon="💬", layout="wide")
st.title("1. RAG Document Chat (Local Ollama)")

for key, default in [
    ("messages", []),
    ("vectorstore", None),
    ("doc_registry", []),
    ("query_count", 0),
    ("token_usage", []),
    ("indexed_docs_store", {}),
    ("ollama_model", "llama3"),
]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("### Local Ollama Settings")
    st.session_state.ollama_model = st.selectbox(
        "Ollama Model",
        ["llama3", "mistral"],
        index=0 if st.session_state.ollama_model == "llama3" else 1,
    )
    top_k = st.slider("Retrieved Chunks (Top-K)", 1, 8, 4)


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))


def retrieve_chunks(query: str, k: int = 4) -> list[dict]:
    all_items = []
    for doc_name, info in st.session_state.indexed_docs_store.items():
        for idx, chunk_text in enumerate(info.get("chunks", [])):
            all_items.append(
                {
                    "source": doc_name,
                    "chunk_index": idx,
                    "text": chunk_text,
                }
            )
    q_tokens = tokenize(query)
    scored = []
    for item in all_items:
        c_tokens = tokenize(item["text"])
        score = (len(q_tokens & c_tokens) / (len(q_tokens) ** 0.5)) if q_tokens else 0.0
        scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:k]]


def stream_ollama_answer(question: str, sources: list[dict], model_name: str):
    context = "\n\n".join(
        f"[{s['source']} - Chunk {s['chunk_index']}]\n{s['text']}" for s in sources
    )
    prompt = (
        "Answer using ONLY the provided document context. Cite the source document names. "
        "If the answer is not in the context, state clearly that it is not found in the uploaded documents.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": 0.2},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        full_text = ""
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("response", "")
                if token:
                    full_text += token
                    yield token
                if data.get("done"):
                    break
        st.session_state["_last_usage"] = (len(prompt.split()), len(full_text.split()))
        return
    except Exception as exc:
        st.warning(f"Local Ollama ({model_name}) unreachable ({exc}). Showing grounded context summary:")
        fallback = "Based on the retrieved document chunks:\n\n" + "\n".join(
            f"- **{s['source']}** (Chunk {s['chunk_index']}): {s['text']}" for s in sources
        )
        for line in fallback.splitlines(keepends=True):
            yield line
        st.session_state["_last_usage"] = (len(prompt.split()), len(fallback.split()))


has_docs = len(st.session_state.doc_registry) > 0

if not has_docs:
    st.warning("Please upload documents on the Documents page first.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources used"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']}** (Chunk {s['chunk_index']})")
                    st.write(s["text"])

user_q = st.chat_input(
    "Ask a question about your uploaded documents...",
    disabled=not has_docs,
)

if user_q and user_q.strip() and has_docs:
    q = user_q.strip()
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    sources = retrieve_chunks(q, k=top_k)
    with st.chat_message("assistant"):
        final_answer = st.write_stream(
            stream_ollama_answer(q, sources, st.session_state.ollama_model)
        )
        if isinstance(final_answer, list):
            final_answer = "".join(final_answer)
        with st.expander("Sources used"):
            for s in sources:
                st.markdown(f"**{s['source']}** (Chunk {s['chunk_index']})")
                st.write(s["text"])

    p_tok, c_tok = st.session_state.pop(
        "_last_usage", (len(q.split()) * 2, len(str(final_answer).split()))
    )
    st.session_state.query_count += 1
    st.session_state.messages.append(
        {"role": "assistant", "content": str(final_answer), "sources": sources}
    )
    primary_doc = sources[0]["source"] if sources else st.session_state.doc_registry[0]["Name"]
    st.session_state.token_usage.append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "question": q,
            "document": primary_doc,
        }
    )
