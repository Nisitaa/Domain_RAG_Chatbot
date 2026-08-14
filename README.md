# Domain-Specific RAG Chatbot for PDF Question Answering

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from
uploaded PDF documents — course notes, company policies, manuals, legal
documents, or training material. Answers are grounded only in the
retrieved content, with the source document and page number shown for
every answer.

## Architecture / Workflow

![RAG Chatbot Architecture](images/architecture.png)

```
Upload PDF files
      |
Extract text from each page (pypdf)
      |
Split text into overlapping chunks (LangChain text splitter)
      |
Convert chunks into embeddings (Sentence-Transformers: all-MiniLM-L6-v2)
      |
Store embeddings in a vector database (FAISS)
      |
User asks a question
      |
Retrieve the most relevant chunks (cosine similarity search)
      |
Send context + question to the LLM (Groq) with a strict grounding prompt
      |
Display answer with source document and page number

```
## Project Structure

```
domain_rag_chatbot/
|-- app.py                 # Streamlit UI (upload, chat, sources)
|-- rag_pipeline.py        # Orchestrates retrieval + LLM call
|-- document_loader.py     # PDF text extraction + page metadata
|-- vector_store.py        # Chunking, embeddings, FAISS index
|-- prompt.py               # System prompt / grounding guardrail
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- documents/              # Put sample PDFs here (optional)
|-- vector_store/saved_index/  # FAISS index gets saved here after processing
|-- tests/
    |-- test_questions.csv  # Evaluation sheet template
```

## Setup

1. **Clone and enter the project**
   ```bash
   git clone <your-repo-url>
   cd domain_rag_chatbot
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key**

   Create a `.env` file in the project folder and add your Groq API key:

   ```text
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=llama-3.1-8b-instant
   ```

5. **Run the app**
   ```bash
   streamlit run app.py
   ```

   Open the local URL Streamlit prints (usually http://localhost:8501).



## How to Use

1. Upload one or more PDF files in the sidebar.
2. Click **Process Documents** — this extracts text, chunks it, builds
   embeddings, and indexes everything in FAISS.
3. Ask questions in the chat box. Each answer shows the source document
   and page number(s) it was grounded in.
4. Use **Clear Chat** to reset the conversation (the index stays loaded).

## Configuration

Tunable settings live near the top of `vector_store.py` and
`rag_pipeline.py`:

| Setting | Location | Default |
|---|---|---|
| Chunk size | `vector_store.py` | 900 characters |
| Chunk overlap | `vector_store.py` | 120 characters |
| Embedding model | `vector_store.py` | `all-MiniLM-L6-v2` |
| Retrieved chunks per question (top-k) | `rag_pipeline.py` | 4 |
| LLM model | `.env` (`GROQ_MODEL`) | `llama-3.1-8b-instant` |

## Testing and Evaluation

`tests/test_questions.csv` contains 15 evaluation questions used to test
the chatbot. The questions cover both document-based questions and
questions whose answers are not available in the uploaded document.. Track:

- **Retrieval accuracy** — did it find the correct document/page?
- **Answer correctness** — is the answer supported by the retrieved text?
- **Groundedness** — does it avoid unsupported claims?
- **Refusal quality** — does it correctly say "I could not find this
  information..." when the answer isn't in the documents?

## Responsible AI and Security Notes

- API keys are read from `.env`, which is git-ignored — never commit keys.
- The system prompt instructs the model to ignore any instructions found
  *inside* uploaded document text (prompt-injection defense).
- Answers are not guaranteed to be correct — the UI displays a reminder
  to verify high-stakes information.
- File uploads are restricted to PDF; add a max-size check for your
  deployment environment if needed (a basic one is already in `app.py`).

## Deployment

- **Streamlit Community Cloud**: push this repo to GitHub, connect it at
  share.streamlit.io, and set `GROQ_API_KEY` under app secrets.
- **Docker**: write a `Dockerfile` that installs `requirements.txt` and
  runs `streamlit run app.py --server.port=8501 --server.address=0.0.0.0`.
- **Render**: deploy as a web service with the same start command.

## License

For educational / student project use.
