# GenAI & Data Analytics Workflow Guide

## Data Analysis Best Practices
- Always validate row counts, column names, and data types before running aggregations or visualizations.
- Use clear group-by keys such as region or category when summarizing revenue and order volumes.
- Keep charts clean with explicit axis labels and titles so insights are easy to read.

## Retrieval-Augmented Generation (RAG) Overview
- RAG splits source documents into overlapping chunks, indexes them, and retrieves the most relevant passages for a user query.
- Grounding answers in retrieved source chunks reduces hallucination and allows displaying exact source citations.
- When external API quota is unavailable, a local retriever and local LLM (such as Ollama) or extractive grounding can still answer questions from indexed documents.
