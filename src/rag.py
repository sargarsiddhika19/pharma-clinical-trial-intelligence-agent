from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]

class LocalEvidenceRetriever:
    """Small local retrieval demo. TF-IDF is a lexical baseline, not a clinical knowledge base."""
    def __init__(self):
        path = ROOT / "documents" / "evidence_notes.txt"
        self.text = path.read_text(encoding="utf-8")
        self.chunks = [x.strip() for x in self.text.split("\n") if len(x.strip()) > 30]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.chunks)

    def search(self, query, k=3):
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix).ravel()
        indices = scores.argsort()[::-1][:k]
        return [{"text": self.chunks[i], "score": float(scores[i])} for i in indices if scores[i] > 0]

def optional_llm_answer(question, context):
    """Optional OpenAI-powered Q&A. Uses only the local project notes, never patient records."""
    import os
    from openai import OpenAI
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return "LLM is not configured. Add OPENAI_API_KEY to your local .env file. Retrieved context:\n" + "\n".join(context)
    client = OpenAI(api_key=key)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role":"system","content":"Answer only from the supplied context. If it does not contain the answer, say so. This is an educational synthetic-data demo, not clinical advice."},
            {"role":"user","content":f"Context:\n{chr(10).join(context)}\n\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content
