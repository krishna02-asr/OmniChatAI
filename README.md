# OmniChat

OmniChat is a chatbot built with Streamlit and the Groq API. Upload PDF or text files and ask
questions about them: it answers from those files and shows which file, page and passage it used.
It also reads images (up to 5 per message), takes voice messages, can search the web, and saves
your conversations.

## Running it

You need Python 3.10 or newer and a Groq API key.

```
pip install -r requirements.txt
cp .env.example .env      # then put your key in .env
streamlit run app.py
```

The first run downloads two small ONNX models (embeddings ~90 MB, reranker ~80 MB). There is no
PyTorch dependency.

Model names can be changed in `.env` without touching code. If a configured model is not available
on your Groq account, the sidebar says which one.

## How a turn works

1. **Model choice.** A message with images goes to the vision model; with "Search the web" on it
   goes to `groq/compound-mini`; otherwise to `gpt-oss-120b` with low reasoning effort.
2. **History.** Only the newest message carries images; older images are replaced by a short
   note, so they are never uploaded twice. History is trimmed to a token budget, and turns that no
   longer fit are summarised by the fast model and added to the system prompt.
3. **Retrieval** (when documents are loaded):
   - follow-up questions are rewritten into standalone queries by `llama-3.1-8b-instant`
   - hybrid search: dense embeddings (`all-MiniLM-L6-v2`) plus BM25 keyword search, merged with
     reciprocal-rank fusion
   - the top 20 candidates are reranked with a cross-encoder (`ms-marco-MiniLM-L-6-v2`) and the
     best 4 are used
   - passages are wrapped in a `<documents>` block inside the user message; the system prompt
     tells the model to treat it as data, so instructions hidden in a document are not obeyed
4. **Failure handling.** If a request fails or you press Stop, the unanswered message is taken out
   of the history and a Retry button appears. The last answer can be regenerated.

Documents are split on sentence boundaries (headings and list items stay separate) into passages
of about 200 tokens with one sentence of overlap. Files are tracked by content hash, so uploading a
new version with the same name is re-indexed, and an unchanged file is never embedded twice.
Scanned PDF pages with no text layer are read by the vision model (OCR).

## Files

```
app.py        Streamlit page and the logic for one chat turn
config.py     model names, limits and retrieval settings (overridable from .env)
llm.py        Groq client, system prompt, streaming, query rewrite, summaries, OCR
rag.py        reading files, chunking, embeddings, hybrid search, reranking
storage.py    saved conversations (SQLite, omnichat.db)
helpers.py    message parsing, context trimming, export, text for speech
audio.py      speech to text and text to speech
vision.py     resizing images before they are sent
styles.py     CSS for the page
tests/        offline tests (no API calls, no model downloads): python -m pytest tests
```

## Known limits

- Uploaded documents are kept per browser session; after a page refresh, upload them again
  (indexing is cached, so this is instant for files already processed).
- Search uses an in-memory matrix. That is fine up to roughly 100k passages; beyond that, use a
  vector index such as FAISS.
- Images are stored inside the SQLite database with the chat.
