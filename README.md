# Enterprise RAG Document Assistant

A local retrieval-augmented question answering starter. It indexes Markdown files, retrieves relevant passages with TF-IDF, and returns cited source excerpts. The demo does not call a generative model, so it cannot invent a synthesized answer; the retrieved passages are the evidence to review.

## Run
Python 3.10+.

```bash
pip install -r requirements.txt
uvicorn rag_demo:app --reload
```
Open http://127.0.0.1:8000/docs and POST to `/ask` with `{"question":"How do I request leave?"}`. The included handbook is illustrative and contains no real company policy.

## Design notes
- Markdown documents are split into short passages and indexed in memory on startup.
- TF-IDF cosine similarity provides a transparent lexical retrieval baseline.
- Each returned passage includes its file name and a relevance score.
- No uploaded documents are persisted; this demo only indexes the checked-in examples.

## Limits
This is a retrieval prototype, not a production enterprise assistant. It has no access control, document-level permissions, encryption at rest, audit trail, durable vector store, or LLM answer generation. Do not index confidential documents without adding those controls. Scores are retrieval similarities, not calibrated confidence.
