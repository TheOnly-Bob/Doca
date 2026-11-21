"""
Doca - Vector Store & Retrieval Engine (ChromaDB + Multilingual Embeddings)
Indexes regulatory chunks with metadata filtering (country, institution, page, article_id, ocr, ocr_confidence).
Supports similarity threshold cutoff and dual-side retrieval for cross-border mobility queries.
Operates with local cached embeddings (HF_HUB_OFFLINE=1).
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

# Enforce strictly offline execution for HuggingFace / Transformers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "data" / "models"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "doca_regulations"


class DocaVectorStore:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        persist_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
        similarity_threshold: float = 0.40
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir or MODELS_DIR)
        self.persist_dir = Path(persist_dir or CHROMA_DIR)
        self.similarity_threshold = similarity_threshold

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # 1. Initialize SentenceTransformer with local cache
        print(f"[Doca Store] Loading embedding model '{self.model_name}' (cache: {self.cache_dir})...")
        self.embedder = SentenceTransformer(
            self.model_name,
            cache_folder=str(self.cache_dir)
        )
        
        # Lock down offline mode after model is cached
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        print("[Doca Store] Local embedding cache locked (HF_HUB_OFFLINE=1).")

        # 2. Initialize Persistent ChromaDB Client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def index_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """Indexes structured chunks into ChromaDB with metadata."""
        if not chunks:
            print("[Doca Store] No chunks to index.")
            return 0

        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        
        metadatas = []
        for c in chunks:
            # ChromaDB metadata must be str, int, float, or bool
            conf = c.get("ocr_confidence")
            conf_val = float(conf) if conf is not None else -1.0
            metadatas.append({
                "document_name": str(c["document_name"]),
                "page_number": int(c["page_number"]),
                "article_id": str(c["article_id"]),
                "has_explicit_article_id": bool(c.get("has_explicit_article_id", False)),
                "institution": str(c["institution"]),
                "country": str(c["country"]),
                "language": str(c["language"]),
                "ocr": bool(c.get("ocr", False)),
                "ocr_confidence": conf_val
            })

        print(f"[Doca Store] Computing embeddings for {len(documents)} chunks...")
        embeddings = self.embedder.encode(documents, convert_to_numpy=True).tolist()

        print(f"[Doca Store] Upserting into Chroma collection '{COLLECTION_NAME}'...")
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        total_count = self.collection.count()
        print(f"[Doca Store] Successfully indexed {len(ids)} chunks. Total in collection: {total_count}")
        return len(ids)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        country: Optional[str] = None,
        institution: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Retrieves top_k chunks matching query, with cosine similarity scores.
        Applies similarity threshold filtering and formats citation warning flags.
        """
        query_embedding = self.embedder.encode([query], convert_to_numpy=True).tolist()

        # Build metadata filter if specified
        where_filter = None
        if country and institution:
            where_filter = {"$and": [{"country": country}, {"institution": institution}]}
        elif country:
            where_filter = {"country": country}
        elif institution:
            where_filter = {"institution": institution}

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_items = []
        max_similarity = 0.0

        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0]

            for doc_text, meta, dist in zip(docs, metas, distances):
                # Cosine distance in Chroma: similarity = 1 - distance
                similarity = round(float(1.0 - dist), 4)
                if similarity > max_similarity:
                    max_similarity = similarity

                # Check if citation requires OCR warning
                is_ocr = meta.get("ocr", False)
                conf = meta.get("ocr_confidence", -1.0)
                ocr_warning = None
                if is_ocr and (conf < 80.0):
                    ocr_warning = "OCR text, verify in the original"

                retrieved_items.append({
                    "document_name": meta["document_name"],
                    "page_number": meta["page_number"],
                    "article_id": meta["article_id"],
                    "institution": meta["institution"],
                    "country": meta["country"],
                    "similarity": similarity,
                    "ocr": is_ocr,
                    "ocr_confidence": conf if conf >= 0 else None,
                    "ocr_warning": ocr_warning,
                    "text": doc_text
                })

        # Threshold check: abstain if max similarity < threshold
        is_answerable = max_similarity >= self.similarity_threshold

        return {
            "query": query,
            "max_similarity": max_similarity,
            "threshold": self.similarity_threshold,
            "is_answerable": is_answerable,
            "results": retrieved_items
        }

    def retrieve_cross_border(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Performs dual isolated retrievals for cross-border / mobility queries:
        one for Tunisia, one for Algeria.
        """
        tunisia_res = self.retrieve(query, top_k=top_k, country="Tunisie")
        algeria_res = self.retrieve(query, top_k=top_k, country="Algérie")

        return {
            "query": query,
            "tunisia": tunisia_res,
            "algeria": algeria_res,
            "cross_border": True,
            "advisory_note": (
                "Must be confirmed directly with the International Relations Office / "
                "À confirmer impérativement auprès du Bureau des Relations Internationales / "
                "يرجى التأكيد مع مكتب العلاقات الدولية"
            )
        }


def index_ingested_chunks():
    """CLI helper to index data/ingested_chunks.json."""
    chunks_path = BASE_DIR / "data" / "ingested_chunks.json"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Run src.ingest first to produce {chunks_path}")

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    store = DocaVectorStore()
    store.index_chunks(chunks)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    index_ingested_chunks()
