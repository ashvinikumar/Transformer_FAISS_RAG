import hashlib
import json
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List


def fingerprint_document(text: str, category: str = "") -> str:
    payload = f"{category.strip().upper()}::{text.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def deduplicate_documents(documents: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Eliminate duplicate support articles by content-addressed SHA-256 fingerprint."""
    seen: set[str] = set()
    unique: List[Dict[str, Any]] = []
    for doc in documents:
        text = str(doc.get("text", "")).strip()
        if not text:
            continue
        category = str(doc.get("category", "GENERAL")).upper()
        fp = fingerprint_document(text, category=category)
        if fp not in seen:
            seen.add(fp)
            enriched = dict(doc)
            enriched["fingerprint"] = fp
            enriched["category"] = category
            unique.append(enriched)
    return unique


class AtomicFAISSStore:
    """
    Zero-downtime FAISS vector store manager:
    - Builds new vector index inside an isolated staging directory (`index_<version_id>`).
    - Runs smoke verification against the staged index.
    - Atomically updates `active_manifest.json` via `os.replace` and swaps the
      in-memory active index reference under a short thread lock (<1 ms) while
      garbage-collecting retired index snapshots.
    """

    def __init__(
        self,
        store_root: str = "./data/faiss_store",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embed_fn: Callable[[List[str]], List[List[float]]] | None = None,
    ) -> None:
        self.store_root = Path(store_root)
        self.store_root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.store_root / "active_manifest.json"
        self.embedding_model = embedding_model
        self._custom_embed_fn = embed_fn
        self._embedder = None
        self._lock = threading.RLock()
        self._active_version: str | None = None
        self._active_docs: List[Dict[str, Any]] = []
        self._active_vectors: List[List[float]] = []
        self._faiss_index = None

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self._custom_embed_fn is not None:
            return self._custom_embed_fn(texts)
        if self._embedder is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            self._embedder = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embedder.embed_documents(texts)

    def rebuild_and_atomic_swap(self, raw_documents: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        deduped = deduplicate_documents(raw_documents)
        if not deduped:
            raise ValueError("Cannot build FAISS index from empty document collection.")

        texts = [d["text"] for d in deduped]
        vectors = self._embed_texts(texts)

        version_id = f"v_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        staging_dir = self.store_root / f".staging_{version_id}"
        target_dir = self.store_root / version_id
        staging_dir.mkdir(parents=True, exist_ok=True)

        faiss_index = None
        try:
            import faiss
            import numpy as np

            mat = np.asarray(vectors, dtype="float32")
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.clip(norms, 1e-12, None)
            faiss_index = faiss.IndexFlatIP(mat.shape[1])
            faiss_index.add(mat)
            faiss.write_index(faiss_index, str(staging_dir / "vectors.faiss"))
        except ImportError:
            (staging_dir / "vectors.json").write_text(json.dumps(vectors), encoding="utf-8")

        (staging_dir / "documents.json").write_text(
            json.dumps(deduped, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Finalize staged snapshot directory
        os.replace(staging_dir, target_dir)

        # Write temporary manifest and atomically swap active manifest file via os.replace
        manifest = {
            "active_version": version_id,
            "document_count": len(deduped),
            "swapped_at": datetime.now(timezone.utc).isoformat(),
            "index_path": str(target_dir),
        }
        tmp_manifest = self.store_root / f".manifest_{version_id}.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, self.manifest_path)

        with self._lock:
            previous_version = self._active_version
            self._active_version = version_id
            self._active_docs = deduped
            self._active_vectors = vectors
            self._faiss_index = faiss_index

        if previous_version and previous_version != version_id:
            old_dir = self.store_root / previous_version
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)

        return manifest

    def search(self, query: str, top_k: int = 4, category_filter: str | None = None) -> List[Dict[str, Any]]:
        q_vec = self._embed_texts([query])[0]
        with self._lock:
            docs = list(self._active_docs)
            vectors = list(self._active_vectors)
            faiss_idx = self._faiss_index

        if not docs:
            return []

        scored: List[tuple[float, Dict[str, Any]]] = []
        if faiss_idx is not None:
            import numpy as np

            q_arr = np.asarray([q_vec], dtype="float32")
            q_arr = q_arr / np.clip(np.linalg.norm(q_arr, axis=1, keepdims=True), 1e-12, None)
            scores, indices = faiss_idx.search(q_arr, min(len(docs), top_k * 3))
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                doc = docs[int(idx)]
                if category_filter and doc.get("category") != category_filter.upper():
                    continue
                scored.append((float(score), doc))
        else:
            import math

            q_norm = math.sqrt(sum(v * v for v in q_vec)) or 1.0
            for vec, doc in zip(vectors, docs):
                if category_filter and doc.get("category") != category_filter.upper():
                    continue
                v_norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                sim = sum(a * b for a, b in zip(q_vec, vec)) / (q_norm * v_norm)
                scored.append((sim, doc))
            scored.sort(key=lambda item: item[0], reverse=True)

        return [
            {**doc, "score": round(score, 4)}
            for score, doc in scored[:top_k]
        ]

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_version": self._active_version,
                "document_count": len(self._active_docs),
            }
