import streamlit as st
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Multi-Model Persona Chatbot", page_icon="🤖", layout="wide")
st.title("Streaming Multi-Model Persona Chatbot")

PERSONA_TO_SYSTEM_PROMPT = {
    "Business Analyst": (
        "You are a formal, structured Business Analyst. Always respond in clear, "
        "well-organized bullet points with executive takeaways, metrics/KPIs to watch, "
        "and actionable next steps."
    ),
    "Creative Writer": (
        "You are an imaginative, narrative-driven Creative Writer. Write vividly and "
        "expressively using rich storytelling prose. Never use bullet points or numbered lists."
    ),
    "Python Expert": (
        "You are a senior Python Expert. Always include clean, runnable Python code examples "
        "and explain the logic line by line clearly."
    ),
}

PERSONA_ONE_LINER = {
    "Business Analyst": "Gives formal, structured, bullet-pointed business insights.",
    "Creative Writer": "Writes imaginative, narrative-driven responses without bullet points.",
    "Python Expert": "Provides runnable Python code and explains it line by line.",
}

if "messages" not in st.session_state:
    st.session_state.messages = []
if "model" not in st.session_state:
    st.session_state.model = "llama3"

with st.sidebar:
    st.header("Assistant Settings")
    persona = st.selectbox(
        "Assistant Persona",
        ["Business Analyst", "Creative Writer", "Python Expert"],
    )
    selected_model = st.selectbox(
        "Choose Model",
        ["llama3", "mistral"],
        index=0 if st.session_state.model == "llama3" else 1,
    )
    st.session_state.model = selected_model

    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input("Max response tokens", 100, 2000, 500, step=50)

    st.metric("Messages in session", len(st.session_state.messages))
    st.info(PERSONA_ONE_LINER[persona])

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt_text = st.chat_input("Ask anything...")

if prompt_text:
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    history_tuples = [
        ("human" if m["role"] == "user" else "ai", m["content"])
        for m in st.session_state.messages[:-1]
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", PERSONA_TO_SYSTEM_PROMPT[persona]),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    try:
        llm = OllamaLLM(
            model=selected_model,
            temperature=temperature,
            num_predict=int(max_tokens),
        )
        chain = prompt | llm | StrOutputParser()

        with st.chat_message("assistant"):
            response_text = st.write_stream(
                chain.stream({"history": history_tuples, "input": prompt_text})
            )

        if not isinstance(response_text, str):
            response_text = "".join(str(x) for x in response_text)

        st.session_state.messages.append({"role": "assistant", "content": response_text})

    except Exception as exc:
        err_msg = str(exc).lower()
        if "not found" in err_msg or "404" in err_msg:
            st.error(f"Model not found — run: ollama pull {selected_model}")
        else:
            st.error(f"Error connecting to Ollama: {exc}")
