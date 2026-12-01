import io
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_MODEL = "gpt-4o-mini"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def get_openai_api_key() -> str:
    if "OPENAI_API_KEY" in os.environ and os.environ["OPENAI_API_KEY"].strip():
        return os.environ["OPENAI_API_KEY"].strip()
    try:
        if "OPENAI_API_KEY" in st.secrets and str(st.secrets["OPENAI_API_KEY"]).strip():
            return str(st.secrets["OPENAI_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def call_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0},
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


def extract_python_code(raw_text: str) -> str:
    text = raw_text.strip()
    if "```python" in text:
        text = text.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0]
    return text.strip()


def deterministic_fallback(df: pd.DataFrame, question: str):
    q = question.lower()
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    target_num = "revenue" if "revenue" in df.columns else (num_cols[0] if num_cols else None)

    if any(w in q for w in ["chart", "plot", "graph", "bar"]):
        group_col = "category" if "category" in df.columns else ("region" if "region" in df.columns else (cat_cols[0] if cat_cols else None))
        if group_col and target_num:
            grouped = df.groupby(group_col, as_index=False)[target_num].sum()
            return px.bar(grouped, x=group_col, y=target_num, title=question.strip())

    if "by region" in q or "region" in q:
        if "region" in df.columns and target_num:
            return df.groupby("region", as_index=False)[target_num].sum()

    if "by category" in q or "category" in q:
        if "category" in df.columns and target_num:
            return df.groupby("category", as_index=False)[target_num].sum()

    if "total" in q and target_num:
        return float(df[target_num].sum())

    if target_num:
        return float(df[target_num].sum())
    return df.head(5)


st.set_page_config(page_title="Live CSV / Excel Data Analyser", layout="wide")
st.title("Live CSV / Excel Data Analyser (Natural Language + PandasAI)")

api_key = get_openai_api_key()
if not api_key:
    st.info(
        "OPENAI_API_KEY illa — local Ollama (`llama3`) matthu automatic pandas/Plotly engine use aagtha ide."
    )

if "query_history" not in st.session_state:
    st.session_state.query_history = []
if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []
if "active_question" not in st.session_state:
    st.session_state.active_question = ""
if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = None


@st.cache_data
def load_uploaded_data(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    ext = Path(file_name).suffix.lower()
    buf = io.BytesIO(file_bytes)
    if ext == ".csv":
        return pd.read_csv(buf)
    if ext == ".xlsx":
        return pd.read_excel(buf, engine="openpyxl")
    raise ValueError("Unsupported file type. Upload a .csv or .xlsx file.")


def generate_suggested_questions(df: pd.DataFrame) -> list[str]:
    return [
        "What is the total revenue?",
        "Show total revenue by region",
        "Create a bar chart of revenue by category",
        "What are the top 5 rows by revenue?",
    ]


def run_nl_pandas_query(df: pd.DataFrame, question: str, key: str):
    schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
    sample = df.head(5).to_dict(orient="records")
    prompt = (
        f"You are a Python pandas and plotly.express expert. Given a pandas DataFrame `df` "
        f"with columns/types {schema} and sample rows {sample}, write Python code to answer: '{question}'.\n"
        "Rules:\n"
        "- Assign the final output to a variable named `result`.\n"
        "- For a numeric total question, assign a single int or float to `result`.\n"
        "- For a grouped/table question, assign a clean pandas DataFrame to `result`.\n"
        "- For a chart/bar chart question, assign a plotly Figure (`px.bar(...)`) to `result`.\n"
        "- Return ONLY executable Python code without markdown fences."
    )

    code = ""
    if key:
        try:
            client = OpenAI(api_key=key)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            code = extract_python_code(resp.choices[0].message.content or "")
        except Exception:
            code = ""

    if not code:
        try:
            code = extract_python_code(call_ollama(prompt))
        except Exception:
            code = ""

    if code:
        try:
            local_env = {"df": df.copy(), "pd": pd, "px": px, "result": None}
            exec(code, {"__builtins__": __builtins__}, local_env)
            res = local_env.get("result")
            if res is not None:
                return res
        except Exception:
            pass

    return deterministic_fallback(df, question)


uploaded_file = st.file_uploader("Upload your data file", type=["csv", "xlsx"])

if uploaded_file is not None:
    try:
        df = load_uploaded_data(uploaded_file.getvalue(), uploaded_file.name)
        st.success(f"Loaded {len(df)} rows x {len(df.columns)} columns")

        if st.session_state.last_uploaded_name != uploaded_file.name:
            st.session_state.last_uploaded_name = uploaded_file.name
            st.session_state.suggested_questions = generate_suggested_questions(df)

        with st.sidebar:
            st.header("Dataset Summary")
            st.metric("Total Rows", len(df))
            st.metric("Columns", len(df.columns))
            st.write("Column types:", df.dtypes.astype(str).to_dict())

        with st.expander("Preview data (first 10 rows)"):
            st.dataframe(df.head(10), use_container_width=True)

        if st.session_state.suggested_questions:
            st.markdown("**Suggested questions**")
            chip_cols = st.columns(len(st.session_state.suggested_questions))
            for idx, q in enumerate(st.session_state.suggested_questions):
                with chip_cols[idx]:
                    if st.button(q, key=f"sugg_{idx}"):
                        st.session_state.active_question = q

        question = st.text_input(
            "Ask a question about your data:",
            value=st.session_state.active_question,
            placeholder="Which product category had the most sales?",
        )
        run_query = st.button("Run Query")

        if run_query and question.strip():
            with st.spinner("Querying data..."):
                try:
                    result = run_nl_pandas_query(df, question.strip(), api_key)

                    summary_text = ""
                    if hasattr(result, "to_plotly_json"):
                        st.plotly_chart(result, use_container_width=True)
                        summary_text = "Plotly chart generated"
                    elif isinstance(result, pd.DataFrame):
                        st.dataframe(result, use_container_width=True)
                        summary_text = f"DataFrame ({len(result)} rows x {len(result.columns)} cols)"
                    elif isinstance(result, (int, float)):
                        st.success("Numeric answer computed:")
                        st.metric("Result", f"{result:,.2f}" if isinstance(result, float) else f"{result:,}")
                        summary_text = str(result)
                    else:
                        st.success(str(result))
                        st.metric("Answer", str(result)[:60])
                        summary_text = str(result)

                    st.session_state.query_history.append(
                        {
                            "Question": question.strip(),
                            "Answer": summary_text,
                        }
                    )
                except Exception as exc:
                    st.error(f"Query failed: {exc}")

    except Exception as exc:
        st.error(f"Could not read uploaded file: {exc}")

with st.expander("Query history"):
    if st.session_state.query_history:
        st.dataframe(pd.DataFrame(st.session_state.query_history), use_container_width=True)
    else:
        st.caption("No queries run yet.")
