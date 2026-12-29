import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.classifier.preprocessing import (
    ID2LABEL,
    LABEL2ID,
    compute_balanced_class_weights,
    normalize_ticket_text,
)


class SupportTicketDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int = 128) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_bitext_records(dataset_name_or_csv: str) -> tuple[List[str], List[int]]:
    path = Path(dataset_name_or_csv)
    if path.exists() and path.suffix.lower() == ".csv":
        import pandas as pd

        df = pd.read_csv(path)
    else:
        from datasets import load_dataset

        ds = load_dataset(dataset_name_or_csv, split="train")
        df = ds.to_pandas()

    text_col = "instruction" if "instruction" in df.columns else "text"
    cat_col = "category" if "category" in df.columns else "label"

    df = df[[text_col, cat_col]].dropna()
    df[cat_col] = df[cat_col].astype(str).str.upper().str.strip()
    df = df[df[cat_col].isin(LABEL2ID)]

    texts = [normalize_ticket_text(t) for t in df[text_col].tolist()]
    labels = [LABEL2ID[c] for c in df[cat_col].tolist()]
    return texts, labels


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, object]:
    model.eval()
    preds_all: List[int] = []
    labels_all: List[int] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            preds_all.extend(preds)
            labels_all.extend(batch["labels"].tolist())

    macro_f1 = f1_score(labels_all, preds_all, average="macro")
    weighted_f1 = f1_score(labels_all, preds_all, average="weighted")
    acc = accuracy_score(labels_all, preds_all)
    report = classification_report(
        labels_all,
        preds_all,
        target_names=[ID2LABEL[i] for i in range(len(ID2LABEL))],
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "accuracy": round(float(acc), 4),
        "report": report,
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    texts, labels = load_bitext_records(args.dataset)

    x_train, x_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=args.seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=args.seed
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_loader = DataLoader(
        SupportTicketDataset(x_train, y_train, tokenizer, args.max_len),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        SupportTicketDataset(x_val, y_val, tokenizer, args.max_len),
        batch_size=args.batch_size,
    )
    test_loader = DataLoader(
        SupportTicketDataset(x_test, y_test, tokenizer, args.max_len),
        batch_size=args.batch_size,
    )

    class_weights = torch.tensor(compute_balanced_class_weights(y_train), dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        val_metrics = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch}/{args.epochs} | Train Loss: {running_loss / max(1, len(train_loader)):.4f} "
            f"| Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            model.save_pretrained(out_dir / "best_model")
            tokenizer.save_pretrained(out_dir / "best_model")

    best_model = AutoModelForSequenceClassification.from_pretrained(out_dir / "best_model").to(device)
    test_metrics = evaluate(best_model, test_loader, device)
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(f"Test Macro-F1: {test_metrics['macro_f1']:.4f} | Accuracy: {test_metrics['accuracy']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on 27K Bitext support tickets.")
    parser.add_argument(
        "--dataset",
        default="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        help="Hugging Face dataset ID or local CSV path.",
    )
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--output-dir", default="./artifacts/distilbert_intent")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
