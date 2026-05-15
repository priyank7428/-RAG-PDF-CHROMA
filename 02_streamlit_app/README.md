# ChromaDB RAG Streamlit App

A beginner-friendly Retrieval-Augmented Generation app that reads a PDF and answers questions using ChromaDB for vector storage.

---

## What ChromaDB Does

ChromaDB is a vector database that stores text chunks as mathematical vectors (embeddings). When you ask a question, ChromaDB finds the most semantically similar chunks — not just keyword matches.

**Why a vector database is needed:**
- Text is converted to a list of numbers (a vector/embedding)
- ChromaDB stores all these vectors
- When you ask a question, your question is also converted to a vector
- ChromaDB finds the stored vectors closest to your question vector
- Those closest chunks are returned as relevant context

---

## How to Run Locally

```powershell
# Step 1 — Create a virtual environment
python -m venv venv

# Step 2 — Activate it
venv\Scripts\activate

# Step 3 — Install dependencies
pip install -r requirements.txt

# Step 4 — Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## What Happens When OpenAI Key is Absent

- The app still works completely
- It shows the retrieved text chunks from your PDF
- You can read those chunks to find your answer
- No crash, no error — just graceful fallback

## What Happens When OpenAI Key is Present

- Add your key to a `.env` file: `OPENAI_API_KEY=sk-...`
- The app uses `gpt-4o-mini` to generate a natural language answer
- Both the answer AND the source chunks are shown

---

## How Retrieval Works

```
1. You upload a PDF
2. PDF text is extracted using PyPDFLoader
3. Text is split into overlapping chunks (default: 500 chars, 50 overlap)
4. Each chunk is converted to a vector using sentence-transformers
5. Vectors are stored in ChromaDB (persisted to chroma_db/ folder)
6. When you ask a question:
   a. Question is converted to a vector
   b. ChromaDB finds top-k most similar chunk vectors
   c. Those chunks are shown to you
   d. (Optional) Chunks are sent to GPT for a synthesized answer
```

---

## Project Structure

```
02_streamlit_app/
├── app.py              ← Main Streamlit application
├── requirements.txt    ← All Python dependencies
├── README.md           ← This file
├── .gitignore          ← Files to exclude from Git
├── sample.pdf          ← Demo PDF to test with
├── .env.example        ← Template for API keys
└── chroma_db/          ← ChromaDB stores data here (auto-created)
```

---

## Deploy to Streamlit Cloud

See `../03_streamlit_cloud_helper/streamlit_cloud_steps.html` for full deployment instructions.

Quick steps:
1. Push this folder to GitHub
2. Go to share.streamlit.io
3. Connect your GitHub repo
4. Set main file path to `app.py`
5. Click Deploy
