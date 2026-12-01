# Task 5: Production Multi-Page AI App

## Repository and Live Links
- GitHub Repository: [https://github.com/pp6571910-karma/genai-module9-assignment6-prajwal-m](https://github.com/pp6571910-karma/genai-module9-assignment6-prajwal-m)
- Live Streamlit Cloud URL: Add deployed streamlit.app URL here after deploying on share.streamlit.io

## Overview
A 3-page Streamlit application providing:
1. Chat (pages/1_Chat.py): Streaming RAG chat with source citations and token tracking.
2. Documents (pages/2_Documents.py): Upload PDF/TXT files, manage indexed documents, remove files, and re-index.
3. Analytics (pages/3_Analytics.py): KPI metrics, questions per document chart, token usage trend, recent query table, and CSV export.

## Local Setup
Install dependencies: pip install -r task5/requirements.txt
Run app: streamlit run task5/app.py

## Deployment Notes (Streamlit Community Cloud)
- ChromaDB uses an in-memory collection because Streamlit Community Cloud has an ephemeral filesystem. Re-upload documents if a session resets.
- Configure OPENAI_API_KEY in Streamlit Cloud under Settings -> Secrets or in a local .env file.
