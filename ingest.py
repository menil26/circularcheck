import os
import re
import json
import time
from datetime import datetime
import numpy as np
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai

load_dotenv()

CIRCULARS_DIR = "circulars"
INDEX_FILE = "index.npz"
META_FILE = "meta.json"
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
BATCH_SIZE = 50

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_date(text: str, filename: str, filepath: str) -> str:
    """Extract circular date in YYYY-MM-DD format for latest-circular-wins."""
    patterns = [
        (r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", "%Y-%m-%d"),
        (r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b", "%d-%m-%Y"),
        (
            r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+(\d{4})\b",
            "%d-%b-%Y",
        ),
    ]

    for source_str in (text[:1200], filename):
        for pattern, fmt in patterns:
            match = re.search(pattern, source_str, re.IGNORECASE)
            if match:
                g1, g2, g3 = match.groups()
                if fmt == "%d-%b-%Y":
                    g2 = g2[:3].title()
                raw_date = f"{g1}-{g2}-{g3}"
                try:
                    dt = datetime.strptime(raw_date, fmt)
                    return dt.strftime("%Y-%m-%d")
                except ValueError:
                    continue

    mtime = os.path.getmtime(filepath)
    return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into ~900-char chunks with 150-char overlap without cutting sentences."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            window = text[start:end]
            last_break = max(
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("; "),
            )
            if last_break > int(chunk_size * 0.5):
                end = start + last_break + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = max(end - overlap, start + 1)
        if next_start < text_len and text[next_start - 1] != " ":
            space_idx = text.find(" ", next_start)
            if space_idx != -1 and space_idx < end:
                next_start = space_idx + 1
        start = next_start

    return chunks


def load_existing_store() -> tuple[np.ndarray | None, list[dict]]:
    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        data = np.load(INDEX_FILE)
        embeddings = data["embeddings"]
        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return embeddings, meta
    return None, []


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts via Gemini Embedding API and L2-normalize each vector."""
    all_vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
        )
        for emb in response.embeddings:
            vec = np.array(emb.values, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            all_vectors.append(vec)
        if i + BATCH_SIZE < len(texts):
            time.sleep(0.5)
    return np.vstack(all_vectors)


def ingest_circulars() -> int:
    os.makedirs(CIRCULARS_DIR, exist_ok=True)
    existing_embeddings, meta = load_existing_store()
    indexed_files = {item["file"] for item in meta}

    pdf_files = sorted(
        f for f in os.listdir(CIRCULARS_DIR) if f.lower().endswith(".pdf")
    )
    new_pdfs = [f for f in pdf_files if f not in indexed_files]

    if not new_pdfs:
        print("No new PDFs to index.")
        return 0

    new_chunks_meta = []
    for pdf_name in new_pdfs:
        filepath = os.path.join(CIRCULARS_DIR, pdf_name)
        print(f"Reading {pdf_name}...")
        try:
            reader = PdfReader(filepath)
        except Exception as e:
            print(f"Skipping {pdf_name} (read error: {e})")
            continue

        first_page_text = clean_text(reader.pages[0].extract_text() or "") if reader.pages else ""
        doc_date = extract_date(first_page_text, pdf_name, filepath)

        file_chunk_count = 0
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = clean_text(raw_text)
            if not cleaned:
                continue

            chunks = chunk_text(cleaned)
            for chunk in chunks:
                new_chunks_meta.append(
                    {
                        "file": pdf_name,
                        "page": page_num,
                        "date": doc_date,
                        "text": chunk,
                    }
                )
                file_chunk_count += 1

        if file_chunk_count == 0:
            print(f"Warning: {pdf_name} has no selectable text (scanned PDF skipped).")
        else:
            print(f"  -> Extracted {file_chunk_count} chunks (Date: {doc_date})")

    if not new_chunks_meta:
        print("No selectable text chunks extracted from new PDFs.")
        return 0

    print(f"Embedding {len(new_chunks_meta)} new chunks with {EMBED_MODEL}...")
    texts_to_embed = [item["text"] for item in new_chunks_meta]
    new_embeddings = embed_texts(texts_to_embed)

    if existing_embeddings is not None and len(meta) > 0:
        combined_embeddings = np.vstack([existing_embeddings, new_embeddings])
        combined_meta = meta + new_chunks_meta
    else:
        combined_embeddings = new_embeddings
        combined_meta = new_chunks_meta

    np.savez(INDEX_FILE, embeddings=combined_embeddings)
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(combined_meta, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(combined_meta)} total chunks to {INDEX_FILE} and {META_FILE}.")
    return len(new_chunks_meta)


if __name__ == "__main__":
    ingest_circulars()