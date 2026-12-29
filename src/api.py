from contextlib import asynccontextmanager
from typing import Any, Dict, List

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.classifier.predict import IntentPredictor
from src.rag.atomic_faiss_store import AtomicFAISSStore
from src.rag.qa_pipeline import LocalOllamaRAGPipeline

vector_store = AtomicFAISSStore()
intent_predictor = IntentPredictor()
rag_pipeline = LocalOllamaRAGPipeline(vector_store=vector_store, classifier=intent_predictor)
scheduler = BackgroundScheduler()

SEED_KB: List[Dict[str, Any]] = [
    {
        "category": "REFUND",
        "text": "Refunds are processed back to the original payment method within 5-7 business days after return inspection.",
    },
    {
        "category": "ORDER",
        "text": "Orders can be modified or updated within 60 minutes of placement from the Account > Orders dashboard.",
    },
    {
        "category": "SHIPPING",
        "text": "Standard shipping delivers in 3-5 business days; express overnight tracking updates every 4 hours.",
    },
]


def scheduled_weekly_reingest() -> None:
    if vector_store.status()["document_count"] > 0:
        vector_store.rebuild_and_atomic_swap(SEED_KB)


@asynccontextmanager
async def lifespan(_: FastAPI):
    scheduler.add_job(scheduled_weekly_reingest, "interval", weeks=1, id="weekly_faiss_swap")
    scheduler.start()
    yield
    scheduler.shutdown(wait=False)


app = FastAPI(
    title="DistilBERT Ticket Classifier & Zero-Downtime FAISS RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


class TicketRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000)


class ReingestRequest(BaseModel):
    documents: List[Dict[str, Any]]


@app.get("/index/status")
def index_status() -> Dict[str, Any]:
    return vector_store.status()


@app.post("/classify")
def classify_ticket(req: TicketRequest) -> Dict[str, Any]:
    return intent_predictor.predict(req.text)


@app.post("/reingest")
def trigger_atomic_reingest(req: ReingestRequest) -> Dict[str, Any]:
    return vector_store.rebuild_and_atomic_swap(req.documents)


@app.post("/ask")
def ask_rag(req: TicketRequest) -> Dict[str, Any]:
    return rag_pipeline.answer_ticket(req.text)
