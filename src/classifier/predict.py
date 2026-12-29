from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.classifier.preprocessing import ID2LABEL, normalize_ticket_text


class IntentPredictor:
    """Low-latency fine-tuned DistilBERT ticket classifier for RAG intent routing."""

    def __init__(self, checkpoint_dir: str = "./artifacts/distilbert_intent/best_model") -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self._tokenizer = None
        self._model = None
        self._device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        model_ref = str(self.checkpoint_dir) if self.checkpoint_dir.exists() else "distilbert-base-uncased"
        self._tokenizer = AutoTokenizer.from_pretrained(model_ref)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_ref,
            num_labels=len(ID2LABEL),
            id2label=ID2LABEL,
        ).to(self._device)
        self._model.eval()

    def predict(self, ticket_text: str, top_k: int = 3) -> Dict[str, object]:
        self._ensure_loaded()
        normalized = normalize_ticket_text(ticket_text)
        encoded = self._tokenizer(
            normalized,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            logits = self._model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            top_probs, top_indices = torch.topk(probs, k=min(top_k, len(ID2LABEL)))

        candidates: List[Dict[str, object]] = [
            {"category": ID2LABEL[int(idx)], "confidence": round(float(prob), 4)}
            for prob, idx in zip(top_probs.cpu(), top_indices.cpu())
        ]
        return {
            "normalized_text": normalized,
            "predicted_category": candidates[0]["category"],
            "confidence": candidates[0]["confidence"],
            "top_candidates": candidates,
        }
