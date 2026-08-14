"""
vector_store.py
----------------
Handles turning extracted page text into overlapping chunks,
embedding those chunks with a Sentence-Transformers model, and
storing / searching them with FAISS.
"""

import os
import pickle
from dataclasses import dataclass, asdict
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_loader import PageRecord

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120

INDEX_FILE = "faiss.index"
META_FILE = "metadata.pkl"


@dataclass
class Chunk:
    text: str
    source: str
    page: int


class VectorStore:
    """
    Thin wrapper around a FAISS index + the embedding model + the
    metadata (source/page) needed to display citations.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.index: faiss.Index | None = None
        self.chunks: List[Chunk] = []

    # ---------- building the index ----------

    def _split_pages_into_chunks(self, pages: List[PageRecord]) -> List[Chunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        chunks: List[Chunk] = []
        for page in pages:
            for piece in splitter.split_text(page.text):
                piece = piece.strip()
                if piece:
                    chunks.append(Chunk(text=piece, source=page.source, page=page.page))
        return chunks

    def build(self, pages: List[PageRecord]) -> None:
        """Build a fresh FAISS index from a list of extracted pages."""
        self.chunks = self._split_pages_into_chunks(pages)

        if not self.chunks:
            raise ValueError("No extractable text was found in the uploaded PDFs.")

        texts = [c.text for c in self.chunks]
        embeddings = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")

        dimension = embeddings.shape[1]
        # Inner product on normalized vectors == cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    # ---------- retrieval ----------

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if self.index is None or not self.chunks:
            raise ValueError("Vector store is empty. Process documents first.")

        query_vec = self.model.encode([query], normalize_embeddings=True)
        query_vec = np.asarray(query_vec, dtype="float32")

        scores, indices = self.index.search(query_vec, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append({
                "text": chunk.text,
                "source": chunk.source,
                "page": chunk.page,
                "score": float(score),
            })
        return results

    # ---------- persistence ----------

    def save(self, directory: str) -> None:
        if self.index is None:
            raise ValueError("Nothing to save — build the index first.")
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, INDEX_FILE))
        with open(os.path.join(directory, META_FILE), "wb") as f:
            pickle.dump([asdict(c) for c in self.chunks], f)

    def load(self, directory: str) -> bool:
        index_path = os.path.join(directory, INDEX_FILE)
        meta_path = os.path.join(directory, META_FILE)
        if not (os.path.exists(index_path) and os.path.exists(meta_path)):
            return False

        self.index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            raw_chunks = pickle.load(f)
        self.chunks = [Chunk(**c) for c in raw_chunks]
        return True
