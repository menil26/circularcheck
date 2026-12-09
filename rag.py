import os
import json
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

INDEX_FILE = "index.npz"
META_FILE = "meta.json"
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"
TOP_K = 4
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.58"))
NOT_FOUND_REPLY = "Not found in official documents. Please contact the office."

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SYSTEM_INSTRUCTION = """You are CircularCheck, an official college circular assistant.
Follow these rules strictly:
1. Answer ONLY using the provided official circular excerpts. Never guess or invent dates, fees, rules, or facts not explicitly stated in the context.
2. If the context does not contain enough information to answer the question, reply ONLY with:
Not found in official documents. Please contact the office.
3. LATEST-CIRCULAR-WINS RULE: Each excerpt includes a Circular Date (YYYY-MM-DD). If two circulars contain conflicting information (such as postponed dates, revised fees, or updated rules), ALWAYS follow the circular with the latest date and briefly note that it updates the older notice.
4. MANDATORY CITATIONS: Cite the exact source file and page number after every factual claim using this exact format: [Circular_Name.pdf, page X].
5. LANGUAGE: Reply in English by default. If the student asks their question in Tamil (or explicitly requests Tamil), reply in Tamil while keeping the exact [Circular_Name.pdf, page X] citation format.
6. Keep answers concise, clear, and student-friendly."""

_cache = {
    "mtime": 0.0,
    "embeddings": None,
    "meta": None,
}


def _get_vector_store() -> tuple[np.ndarray | None, list[dict]]:
    """Load index.npz and meta.json, automatically reloading if watcher.py updates them."""
    if not (os.path.exists(INDEX_FILE) and os.path.exists(META_FILE)):
        return None, []

    current_mtime = max(os.path.getmtime(INDEX_FILE), os.path.getmtime(META_FILE))
    if _cache["embeddings"] is None or current_mtime > _cache["mtime"]:
        data = np.load(INDEX_FILE)
        _cache["embeddings"] = data["embeddings"]
        with open(META_FILE, "r", encoding="utf-8") as f:
            _cache["meta"] = json.load(f)
        _cache["mtime"] = current_mtime

    return _cache["embeddings"], _cache["meta"]


def embed_query(question: str) -> np.ndarray:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
    )
    vec = np.array(response.embeddings[0].values, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def retrieve_top_k(question: str, k: int = TOP_K) -> tuple[list[dict], float]:
    embeddings, meta = _get_vector_store()
    if embeddings is None or len(meta) == 0:
        return [], 0.0

    q_vec = embed_query(question)
    scores = embeddings @ q_vec
    top_indices = np.argsort(scores)[::-1][:k]

    best_score = float(scores[top_indices[0]])
    results = []
    for idx in top_indices:
        chunk = dict(meta[int(idx)])
        chunk["score"] = float(scores[int(idx)])
        results.append(chunk)

    return results, best_score


def answer_question(question: str, return_debug: bool = False):
    question = question.strip()
    if not question:
        return (NOT_FOUND_REPLY, [], 0.0) if return_debug else NOT_FOUND_REPLY

    chunks, best_score = retrieve_top_k(question, k=TOP_K)

    if not chunks or best_score < SIMILARITY_THRESHOLD:
        if return_debug:
            return NOT_FOUND_REPLY, chunks, best_score
        return NOT_FOUND_REPLY

    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- Excerpt {i} [{c['file']}, page {c['page']} | Date: {c['date']}] ---\n{c['text']}"
        )
    context_str = "\n\n".join(context_blocks)

    prompt = f"""Official Circular Context:
{context_str}

Student Question: {question}

Answer using only the context above and include [file, page X] citations:"""

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
        ),
    )

    answer = (response.text or "").strip() or NOT_FOUND_REPLY
    if return_debug:
        return answer, chunks, best_score
    return answer
