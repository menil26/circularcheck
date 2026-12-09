# CircularCheck: Source-Grounded Telegram Assistant for College Circulars

CircularCheck is a Retrieval-Augmented Generation (RAG) Telegram chatbot (`@CircularCheckbot`) that answers student questions strictly from official college circular PDFs with exact document and page citations (`[Circular_Name.pdf, page X]`).

## Key Features
- **Source-Grounded Citations:** Displays the exact circular filename and page number on every response.
- **Zero-Hallucination Guardrail:** Refuses to guess when similarity scores fall below threshold (`Not found in official documents. Please contact the office.`).
- **Latest-Circular-Wins Rule:** Automatically prioritizes newer circulars when deadlines or fees are revised.
- **Bilingual Support:** Handles both English and Tamil queries.
- **Live Auto-Indexing:** Monitors `circulars/` with `watchdog` and updates the vector store automatically.

## Tech Stack
- **Language:** Python 3.13
- **Embeddings & LLM:** Gemini API (`gemini-embedding-001`, `gemini-3.5-flash-lite`)
- **Vector Store:** NumPy cosine similarity (`index.npz` + `meta.json`)
- **PDF Parsing & Watcher:** `pypdf`, `watchdog`
- **Interface:** `python-telegram-bot`

## Evaluation Results (30-Question Benchmark)
- **Answer Accuracy:** 96.0%
- **Citation Accuracy:** 96.0%
- **Correct Refusal Rate:** 100.0%

## Local Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the root folder:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   TELEGRAM_BOT_TOKEN=your_telegram_bot_token
   SIMILARITY_THRESHOLD=0.55
   ```
3. Start the Telegram bot:
   ```bash
   python bot.py
   ```
