"""
rag_pipeline.py
----------------
Ties everything together: takes uploaded PDFs -> builds/loads the
vector store -> on each user question, retrieves the top chunks and
calls the LLM with the strict grounding prompt from prompt.py.
"""

import os
from typing import List, Dict, Tuple

from dotenv import load_dotenv
from groq import Groq

from document_loader import load_pdfs, PageRecord
from vector_store import VectorStore
from prompt import SYSTEM_PROMPT, build_user_prompt, FALLBACK_MESSAGE

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
TOP_K = 4


class RAGPipeline:
    def __init__(self):
        self.store = VectorStore()
        self._client = None  # lazily created so importing this module doesn't require an API key

    # ---------- LLM client ----------

    def _get_client(self) -> Groq:
        if self._client is None:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
                )
            self._client = Groq(api_key=api_key)
        return self._client

    # ---------- ingestion ----------

    def process_uploaded_files(self, files: List[Tuple]) -> int:
        """
        files: list of (file_obj, file_name) tuples.
        Returns the number of chunks indexed.
        """
        pages: List[PageRecord] = load_pdfs(files)
        if not pages:
            raise ValueError("No text could be extracted from the uploaded PDFs.")
        self.store.build(pages)
        return len(self.store.chunks)

    def save_index(self, directory: str = "vector_store/saved_index") -> None:
        self.store.save(directory)

    def load_index(self, directory: str = "vector_store/saved_index") -> bool:
        return self.store.load(directory)

    # ---------- question answering ----------

    def answer(self, question: str, top_k: int = TOP_K) -> Dict:
        """
        Returns a dict: {"answer": str, "sources": [{"source", "page", "score"}]}
        """
        chunks = self.store.search(question, top_k=top_k)

        if not chunks:
            return {"answer": FALLBACK_MESSAGE, "sources": []}

        user_prompt = build_user_prompt(question, chunks)

        client = self._get_client()
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=600,
        )

        answer_text = response.choices[0].message.content.strip()

        sources = [
            {"source": c["source"], "page": c["page"], "score": round(c["score"], 3)}
            for c in chunks
        ]
        return {"answer": answer_text, "sources": sources}
