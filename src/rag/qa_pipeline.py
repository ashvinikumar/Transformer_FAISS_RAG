import os
from typing import Any, Dict

from src.classifier.predict import IntentPredictor
from src.rag.atomic_faiss_store import AtomicFAISSStore


class LocalOllamaRAGPipeline:
    """
    Self-hosted Q&A engine combining DistilBERT intent classification,
    zero-downtime FAISS retrieval, and Ollama-hosted LLaMA 3 synthesis.
    """

    def __init__(
        self,
        vector_store: AtomicFAISSStore | None = None,
        classifier: IntentPredictor | None = None,
        ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3"),
    ) -> None:
        self.store = vector_store or AtomicFAISSStore()
        self.classifier = classifier or IntentPredictor()
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self._llm = None

    def _ensure_llm(self) -> None:
        if self._llm is None:
            from langchain_community.llms import Ollama

            self._llm = Ollama(
                base_url=self.ollama_url,
                model=self.ollama_model,
                temperature=0.1,
            )

    def answer_ticket(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        intent_info = self.classifier.predict(question)
        category = str(intent_info["predicted_category"])

        # First retrieve within predicted intent namespace; broaden if sparse
        passages = self.store.search(question, top_k=top_k, category_filter=category)
        if len(passages) < 2:
            passages = self.store.search(question, top_k=top_k, category_filter=None)

        context_str = "\n\n".join(
            f"[{idx + 1}] ({p.get('category', 'GENERAL')}) {p['text']}"
            for idx, p in enumerate(passages)
        )
        self._ensure_llm()
        prompt = (
            "You are an automated customer-support RAG assistant running locally via LLaMA 3.\n"
            f"Detected Ticket Intent: {category} (confidence={intent_info['confidence']})\n"
            "Use ONLY the retrieved knowledge base articles below to answer accurately and concisely.\n\n"
            f"Retrieved Knowledge:\n{context_str or 'No matching local knowledge articles indexed yet.'}\n\n"
            f"Customer Query: {question}\nResolution:"
        )
        answer = self._llm.invoke(prompt).strip()
        return {
            "question": question,
            "intent": intent_info,
            "retrieved_articles": passages,
            "answer": answer,
            "index_version": self.store.status()["active_version"],
        }
