import pandas as pd
import streamlit as st

st.set_page_config(page_title="Analytics — Task 5", page_icon="📊", layout="wide")
st.title("3. Usage & Retrieval Analytics")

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

usage_df = pd.DataFrame(st.session_state.token_usage)

total_questions = st.session_state.query_count
total_messages = len(st.session_state.messages)
prompt_tokens = int(usage_df["prompt_tokens"].sum()) if not usage_df.empty and "prompt_tokens" in usage_df else 0
completion_tokens = int(usage_df["completion_tokens"].sum()) if not usage_df.empty and "completion_tokens" in usage_df else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Questions", total_questions)
c2.metric("Total Messages", total_messages)
c3.metric("Prompt Tokens Used", prompt_tokens)
c4.metric("Completion Tokens Used", completion_tokens)

st.markdown("### Questions per Document")
if not usage_df.empty and "document" in usage_df:
    doc_counts = usage_df["document"].value_counts()
    st.bar_chart(doc_counts)
else:
    st.info("Ask questions on the Chat page to see questions per document.")

st.markdown("### Token Usage Over Time")
if not usage_df.empty and {"prompt_tokens", "completion_tokens"}.issubset(usage_df.columns):
    line_df = usage_df[["prompt_tokens", "completion_tokens"]].copy()
    line_df.index = [f"Q{i+1}" for i in range(len(line_df))]
    st.line_chart(line_df)
else:
    st.info("No token usage history yet.")

st.markdown("### Last 10 Questions")
if not usage_df.empty:
    recent = usage_df.tail(10)
    st.dataframe(recent, use_container_width=True)
    st.download_button(
        "Export analytics as CSV",
        data=usage_df.to_csv(index=False),
        file_name="analytics.csv",
        mime="text/csv",
    )
else:
    st.info("No questions recorded yet.")
