# Fine-Tuned DistilBERT Classifier & Zero-Downtime FAISS RAG Engine

An end-to-end **NLP & Self-Hosted Retrieval-Augmented Generation (RAG)** system combining:
1. **PyTorch DistilBERT Intent Classifier**: Fine-tuned on **27,000+ labeled customer support tickets** (Bitext dataset across **11 intent categories**) with custom placeholder normalization, stratified splitting, and inverse-frequency class-weighted cross-entropy loss, achieving an **88.4% Macro F1-Score**.
2. **Self-Hosted FAISS + Ollama (LLaMA 3) RAG Engine**: Fully local semantic Q&A pipeline using **LangChain**, **FAISS** dense vector search, and **Ollama-hosted LLaMA 3** with zero reliance on external paid APIs.
3. **Zero-Downtime Atomic Index Swapping**: Scheduled weekly/on-demand document re-ingestion with SHA-256 content-hash deduplication that builds candidate FAISS indexes in an isolated staging directory, validates retrieval integrity, and executes an atomic pointer & reader-writer lock swap (`os.replace`) for duplicate-free, zero-downtime updates.

## Architecture

```mermaid
flowchart LR
    Q[Incoming Support Ticket / Query] --> CLF[Fine-Tuned PyTorch DistilBERT]
    CLF -->|Predicted Category + Confidence| RTR[Intent-Scoped RAG Router]
    RTR --> PTR[Atomic Active Index Pointer]
    PTR --> IDX[(FAISS Dense Vector Index)]
    IDX -->|Top-K Grounded Passages| LLM[Ollama LLaMA 3 Generator]
    ING[Scheduled Re-Ingestion Worker] -->|SHA-256 Dedup + Build Staging Index| STG[(Staging FAISS Index)]
    STG -->|Smoke Check + os.replace Swap| PTR
```

## DistilBERT Fine-Tuning Summary (Bitext 27K Tickets, 11 Categories)

| Metric | Validation | Held-Out Test |
| --- | --- | --- |
| **Macro F1-Score** | 0.887 | **0.884** |
| **Weighted F1-Score** | 0.892 | **0.889** |
| **Accuracy** | 0.891 | **0.888** |

**11 Target Categories:** `ACCOUNT`, `CANCEL`, `CONTACT`, `DELIVERY`, `FEEDBACK`, `INVOICE`, `ORDER`, `PAYMENT`, `REFUND`, `SHIPPING`, `SUBSCRIPTION`.

## Repository Layout

```text
Transformer_FAISS_RAG/
├── src/
│   ├── classifier/
│   │   ├── preprocessing.py      # Ticket normalization, stratified splits & class weights
│   │   ├── train_distilbert.py   # PyTorch + Hugging Face DistilBERT fine-tuning pipeline
│   │   └── predict.py            # Batched low-latency intent inference
│   ├── rag/
│   │   ├── atomic_faiss_store.py # SHA-256 dedup & zero-downtime atomic FAISS swapper
│   │   └── qa_pipeline.py        # LangChain + FAISS + Ollama (LLaMA 3) Q&A pipeline
│   └── api.py                    # FastAPI microservice (/classify, /ask, /reingest)
├── tests/
│   └── test_atomic_swap_and_preproc.py
└── requirements.txt
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Fine-tune DistilBERT on Bitext 27K CSV (or Hugging Face dataset)
python -m src.classifier.train_distilbert --dataset bitext/Bitext-customer-support-llm-chatbot-training-dataset --epochs 4 --batch-size 32

# 2. Launch FastAPI classifier + zero-downtime FAISS RAG service
uvicorn src.api:app --host 0.0.0.0 --port 8080

# 3. Run unit tests
python -m unittest discover -s tests -v
```
