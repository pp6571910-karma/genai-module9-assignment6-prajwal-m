import pandas as pd
import streamlit as st
from keybert import KeyBERT
from transformers import pipeline

st.set_page_config(page_title="Customer Message Analyser", layout="wide")
st.title("Customer Message Analyser")

with st.sidebar:
    st.info(
        "Real-time local NLP dashboard for customer support messages: "
        "detects sentiment, tone/emotion, and top key phrases without paid external APIs."
    )
    language_mode = st.selectbox("Analysis language", ["English", "Multi-lingual"])


@st.cache_resource
def load_sentiment_model(lang_mode: str):
    model_name = (
        "cardiffnlp/twitter-roberta-base-sentiment-latest"
        if lang_mode == "English"
        else "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    )
    return pipeline("sentiment-analysis", model=model_name, top_k=None)


@st.cache_resource
def load_emotion_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )


@st.cache_resource
def load_keybert_model():
    return KeyBERT(model="sentence-transformers/all-MiniLM-L6-v2")


if "history" not in st.session_state:
    st.session_state.history = []

message = st.text_area(
    "Paste customer message:",
    height=200,
    placeholder="Paste a customer support email or chat message here...",
)
analyse_clicked = st.button("Analyse")

if analyse_clicked:
    if not message.strip():
        st.warning("Please paste a customer message before clicking Analyse.")
    else:
        with st.spinner("Analysing..."):
            sent_pipe = load_sentiment_model(language_mode)
            emo_pipe = load_emotion_model()
            kw_model = load_keybert_model()

            sent_scores = sent_pipe(message[:512])[0]
            emo_scores = emo_pipe(message[:512])[0]
            keywords = kw_model.extract_keywords(
                message,
                keyphrase_ngram_range=(1, 3),
                stop_words="english",
                top_n=5,
            )

        top_sent = max(sent_scores, key=lambda x: x["score"])
        top_emo = max(emo_scores, key=lambda x: x["score"])
        top_phrases = [kw for kw, _ in keywords]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                label="Sentiment",
                value=str(top_sent["label"]),
                delta=f"{top_sent['score'] * 100:.1f}%",
            )
        with col2:
            st.metric(
                label="Dominant Emotion",
                value=str(top_emo["label"]),
                delta=f"{top_emo['score'] * 100:.1f}%",
            )
        with col3:
            st.markdown("**Top 5 Key Phrases**")
            if top_phrases:
                st.markdown("\n".join(f"* {p}" for p in top_phrases))
            else:
                st.markdown("* No key phrases extracted")

        with st.expander("Full model output (raw scores)"):
            st.json(
                {
                    "language": language_mode,
                    "sentiment_scores": sent_scores,
                    "emotion_scores": emo_scores,
                    "key_phrases": [{"phrase": k, "score": round(float(s), 4)} for k, s in keywords],
                }
            )

        st.session_state.history.append(
            {
                "Language": language_mode,
                "Message Preview": message.strip().replace("\n", " ")[:80],
                "Sentiment": str(top_sent["label"]),
                "Emotion": str(top_emo["label"]),
                "Top Phrases": ", ".join(top_phrases),
            }
        )

st.subheader("Recent Analyses (Last 5)")
if st.session_state.history:
    recent_df = pd.DataFrame(st.session_state.history[-5:])
    st.dataframe(recent_df, use_container_width=True)
else:
    st.caption("No analyses run yet in this session.")
