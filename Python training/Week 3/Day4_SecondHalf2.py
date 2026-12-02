import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

raw_dataset = (
    load_dataset("fancyzhx/ag_news", split="train")
    .shuffle(seed=42)
    .select(range(2000))
)
split_ds = raw_dataset.train_test_split(
    test_size=0.2, seed=42, stratify_by_column="label"
)
train_ds = split_ds["train"]
val_ds = split_ds["test"]

label_names = train_ds.features["label"].names
num_labels = len(label_names)
print(f"Train size: {len(train_ds)} | Validation size: {len(val_ds)}")
print(f"Labels: {label_names}")

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True)

tokenized_train = train_ds.map(tokenize_fn, batched=True)
tokenized_val = val_ds.map(tokenize_fn, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

id2label = {i: name for i, name in enumerate(label_names)}
label2id = {name: i for i, name in enumerate(label_names)}

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1}

training_args = TrainingArguments(
    output_dir="./distilbert_task2_results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("\n--- Starting DistilBERT Fine-Tuning ---")
start_time = time.time()
trainer.train()
finetune_time = time.time() - start_time
print(f"Fine-tuning completed in {finetune_time:.2f}s")

print("\n--- Metrics Per Epoch ---")
for entry in trainer.state.log_history:
    if "eval_accuracy" in entry:
        epoch_num = round(entry["epoch"])
        print(
            f"Epoch {epoch_num}: accuracy = {entry['eval_accuracy']:.4f}, "
            f"F1 = {entry['eval_f1']:.4f}, eval_loss = {entry['eval_loss']:.4f}"
        )

val_output = trainer.predict(tokenized_val)
val_preds = np.argmax(val_output.predictions, axis=-1)
val_labels = val_output.label_ids

distilbert_acc = accuracy_score(val_labels, val_preds)
distilbert_f1 = f1_score(val_labels, val_preds, average="weighted")

cm = confusion_matrix(val_labels, val_preds)
print("\n--- Validation Confusion Matrix ---")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
disp.plot(cmap="Blues", xticks_rotation=25)
plt.title("DistilBERT Validation Confusion Matrix")
plt.tight_layout()
plt.show()

save_dir = "./saved_distilbert_task2"
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"\nSaved fine-tuned model and tokenizer to '{save_dir}'")

clf_pipe = pipeline(
    "text-classification",
    model=save_dir,
    tokenizer=save_dir,
    device=0 if torch.cuda.is_available() else -1,
)

sample_sentences = [
    "NASA's James Webb telescope captured new infrared images of a distant galaxy.",
    "The central bank signaled a pause on interest rate hikes after cooling inflation.",
    "The striker scored a late header in stoppage time to win the derby.",
    "Security researchers patched a critical vulnerability affecting cloud servers.",
    "Quarterly retail sales beat analyst forecasts ahead of the holiday season.",
]

print("\n--- 5 Sample Sentence Predictions ---")
predictions = clf_pipe(sample_sentences)
for text, pred in zip(sample_sentences, predictions):
    print(
        f"Label: {pred['label']:<10} | Confidence: {pred['score']:.4f} | Text: {text}"
    )

vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(train_ds["text"])
X_val_tfidf = vectorizer.transform(val_ds["text"])

baseline_clf = LogisticRegression(max_iter=1000, random_state=42)
baseline_clf.fit(X_train_tfidf, train_ds["label"])
base_preds = baseline_clf.predict(X_val_tfidf)

base_acc = accuracy_score(val_ds["label"], base_preds)
base_f1 = f1_score(val_ds["label"], base_preds, average="weighted")

print("\n--- Final Model Comparison (Same Validation Split) ---")
print(
    f"DistilBERT Fine-Tuned        -> Accuracy: {distilbert_acc:.4f}, F1: {distilbert_f1:.4f}"
)
print(
    f"TF-IDF + Logistic Regression -> Accuracy: {base_acc:.4f}, F1: {base_f1:.4f}"
)