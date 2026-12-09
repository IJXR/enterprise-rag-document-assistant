"""Local, extractive RAG retrieval starter; no generative model is called."""
from pathlib import Path
import re
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS = Path(__file__).parent / "docs"
def load_chunks():
    chunks = []
    for path in sorted(DOCS.glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if len(block) > 20 and not block.startswith("#"):
                chunks.append({"source": path.name, "text": block})
    return chunks

CHUNKS = load_chunks()
VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
MATRIX = VECTORIZER.fit_transform([c["text"] for c in CHUNKS]) if CHUNKS else None
app = FastAPI(title="Enterprise RAG Retrieval Demo", version="0.1.0")

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=8)

@app.get("/health")
def health():
    return {"status": "ok", "indexed_passages": len(CHUNKS)}

@app.post("/ask")
def ask(request: AskRequest):
    if not CHUNKS:
        return {"answer": "No documents are indexed.", "sources": []}
    q = VECTORIZER.transform([request.question])
    scores = cosine_similarity(q, MATRIX)[0]
    ranked = sorted(range(len(CHUNKS)), key=lambda i: scores[i], reverse=True)[:request.top_k]
    sources = [
        {"id": f"S{i+1}", "file": CHUNKS[idx]["source"],
         "similarity": round(float(scores[idx]), 4), "text": CHUNKS[idx]["text"]}
        for i, idx in enumerate(ranked) if scores[idx] > 0
    ]
    answer = "\n\n".join(f'[{s["id"]}] {s["text"]}' for s in sources)
    if not answer:
        answer = "No matching passage was found. Try different wording or check the indexed documents."
    return {"answer": answer, "sources": sources,
            "note": "Extractive retrieval demo; verify source text. No LLM generation."}
