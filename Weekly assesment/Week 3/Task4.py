import argparse
from contextlib import asynccontextmanager
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
MODEL_DIR = BASE_DIR / "saved_distilbert_feedback"
MODEL_NAME = "distilbert-base-uncased"


def build_dataset(seed=42):
    rng = np.random.default_rng(seed)
    pos = ["Love the fast shipping, works great.", "Helpful support team, smooth experience.", "Great quality, worth the price."]
    neg = ["App crashes at checkout, very frustrating.", "Late delivery and slow support.", "Charged twice, hard to get help."]
    neu = ["Order arrived today, will check later.", "Updated the app, standard behavior.", "Invoice received by email this morning."]

    rows = []
    for _ in range(120):
        rows.append({"text": str(rng.choice(pos)), "label": "positive"})
        rows.append({"text": str(rng.choice(neg)), "label": "negative"})
        rows.append({"text": str(rng.choice(neu)), "label": "neutral"})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


class FeedbackDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def run_training():
    df = build_dataset(seed=42)
    labels = sorted(df["label"].unique())
    label2id = {c: i for i, c in enumerate(labels)}
    id2label = {i: c for c, i in label2id.items()}
    df["label_id"] = df["label"].map(label2id)

    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["label_id"], random_state=42
    )

    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_tr = vec.fit_transform(train_df["text"])
    X_te = vec.transform(test_df["text"])
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, train_df["label_id"])
    tfidf_train_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    tfidf_preds = clf.predict(X_te)
    tfidf_infer_t = time.perf_counter() - t0

    tfidf_acc = accuracy_score(test_df["label_id"], tfidf_preds)
    tfidf_f1 = f1_score(test_df["label_id"], tfidf_preds, average="macro")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tr_enc = tokenizer(list(train_df["text"]), truncation=True, padding=True, max_length=128)
    te_enc = tokenizer(list(test_df["text"]), truncation=True, padding=True, max_length=128)

    tr_ds = FeedbackDataset(tr_enc, train_df["label_id"])
    te_ds = FeedbackDataset(te_enc, test_df["label_id"])

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id
    )

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        y_pred = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
        }

    args = TrainingArguments(
        output_dir=str(BASE_DIR / "distilbert_runs"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=3e-5,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=te_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    bert_train_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    metrics = trainer.evaluate()
    bert_infer_t = time.perf_counter() - t0

    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    comp = pd.DataFrame([
        {
            "Model": "TF-IDF + LogReg",
            "Accuracy": round(tfidf_acc, 4),
            "Macro F1": round(tfidf_f1, 4),
            "Train Time (s)": round(tfidf_train_t, 4),
            "Infer Time (s)": round(tfidf_infer_t, 4),
        },
        {
            "Model": "DistilBERT",
            "Accuracy": round(float(metrics["eval_accuracy"]), 4),
            "Macro F1": round(float(metrics["eval_macro_f1"]), 4),
            "Train Time (s)": round(bert_train_t, 4),
            "Infer Time (s)": round(bert_infer_t, 4),
        },
    ])
    print("\n=== Comparison Table ===")
    print(comp.to_string(index=False))
    csv_path = BASE_DIR / "model_comparison_table.csv"
    comp.to_csv(csv_path, index=False)
    print(f"Saved comparison table CSV to: {csv_path}")

state = {}


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_DIR.exists():
        run_training()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    state["model"] = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    state["model"].eval()
    state["device"] = device
    yield
    state.clear()


app = FastAPI(title="Feedback Classifier", lifespan=lifespan)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    cleaned = req.text.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Text cannot be empty.")

    inputs = state["tokenizer"](cleaned, return_tensors="pt", truncation=True, max_length=128).to(state["device"])
    with torch.no_grad():
        probs = F.softmax(state["model"](**inputs).logits, dim=-1)[0]
        idx = int(torch.argmax(probs).item())
        conf = float(probs[idx].item())

    label = state["model"].config.id2label.get(idx, str(idx))
    return PredictResponse(label=label, confidence=round(conf, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train and print comparison table")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI server")
    args = parser.parse_args()

    if args.train:
        run_training()
    if args.serve:
        import uvicorn
        uvicorn.run("Task4:app", host="127.0.0.1", port=8000, reload=False)

        