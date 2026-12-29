import tempfile
import unittest

from src.classifier.preprocessing import (
    INTENT_CATEGORIES,
    compute_balanced_class_weights,
    normalize_ticket_text,
)
from src.rag.atomic_faiss_store import AtomicFAISSStore, deduplicate_documents


def _toy_embedder(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        vecs.append(
            [
                float(low.count("refund") + low.count("money")),
                float(low.count("ship") + low.count("delivery")),
                float(low.count("cancel") + low.count("order")),
                1.0,
            ]
        )
    return vecs


class TestPreprocessingAndAtomicFAISSSwap(unittest.TestCase):
    def test_ticket_normalization(self) -> None:
        raw = "Hi support@shop.com, where is {{ Order Number }}? Track at https://shop.com/t/123"
        cleaned = normalize_ticket_text(raw)
        self.assertIn("<EMAIL>", cleaned)
        self.assertIn("[ORDER_NUMBER]", cleaned)
        self.assertIn("<URL>", cleaned)
        self.assertEqual(len(INTENT_CATEGORIES), 11)

    def test_balanced_class_weights_upweight_minority(self) -> None:
        labels = [0] * 10 + [1] * 2
        weights = compute_balanced_class_weights(labels, num_classes=2)
        self.assertGreater(weights[1], weights[0])

    def test_deduplication_and_zero_downtime_atomic_swap(self) -> None:
        docs_v1 = [
            {"category": "refund", "text": "Refunds arrive within 5 business days."},
            {"category": "REFUND", "text": "Refunds arrive within 5 business days."},  # duplicate
            {"category": "shipping", "text": "Express shipping arrives next morning."},
        ]
        self.assertEqual(len(deduplicate_documents(docs_v1)), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = AtomicFAISSStore(store_root=tmpdir, embed_fn=_toy_embedder)
            m1 = store.rebuild_and_atomic_swap(docs_v1)
            self.assertEqual(m1["document_count"], 2)
            v1 = m1["active_version"]

            hits = store.search("When will my refund money arrive?", top_k=1)
            self.assertEqual(hits[0]["category"], "REFUND")

            docs_v2 = docs_v1 + [{"category": "cancel", "text": "Cancel any order within 60 minutes."}]
            m2 = store.rebuild_and_atomic_swap(docs_v2)
            self.assertEqual(m2["document_count"], 3)
            self.assertNotEqual(v1, m2["active_version"])


if __name__ == "__main__":
    unittest.main()
