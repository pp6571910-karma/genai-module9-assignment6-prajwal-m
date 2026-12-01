import streamlit as st

st.set_page_config(
    page_title="Multi-Page AI Assistant (Task 5)",
    page_icon="🤖",
    layout="wide",
)

# Shared session state across all pages
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "doc_registry" not in st.session_state:
    st.session_state.doc_registry = []
if "query_count" not in st.session_state:
    st.session_state.query_count = 0
if "token_usage" not in st.session_state:
    st.session_state.token_usage = []
if "indexed_docs_store" not in st.session_state:
    st.session_state.indexed_docs_store = {}

st.title("Multi-Page AI Assistant — Chat, Documents & Analytics")
st.write(
    "Welcome to the Assignment 6 Task 5 multi-page Streamlit application. "
    "Upload documents, ask grounded questions with source citations, and track usage analytics."
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Indexed Documents", len(st.session_state.doc_registry))
with col2:
    st.metric("Total Questions Asked", st.session_state.query_count)
with col3:
    st.metric("Chat Messages", len(st.session_state.messages))

st.markdown("### Navigation Guide")
st.markdown(
    """
- **1_Chat**: Ask questions over uploaded PDF/TXT documents with streaming responses and source citations.
- **2_Documents**: Upload PDF/TXT files, inspect indexed chunks, remove documents, or re-index from scratch.
- **3_Analytics**: View KPI metrics, questions per document, token usage over time, recent queries, and export CSV.
"""
)

st.info(
    "Note for Streamlit Cloud: Vector storage runs in-memory (no persistent disk on free tier). "
    "Re-upload documents if a fresh session starts."
)
