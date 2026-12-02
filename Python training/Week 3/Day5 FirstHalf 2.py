import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")


def train_and_evaluate(X_train, y_train, X_val, y_val, target_name):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.1, 1.0, 5.0, 10.0],
    }

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    val_preds = best_model.predict(X_val)

    acc = accuracy_score(y_val, val_preds)
    macro_f1 = f1_score(y_val, val_preds, average="macro")
    labels = sorted(y_train.unique())
    cm = confusion_matrix(y_val, val_preds, labels=labels)

    print(f"\n==================== {target_name.upper()} ====================")
    print("Best params:", grid.best_params_)
    print(f"Validation Accuracy: {acc:.4f}")
    print(f"Validation Macro F1: {macro_f1:.4f}")
    print("Labels order:", labels)
    print("Confusion Matrix (rows=true, cols=pred):\n", cm)

    return best_model


def guess_reason(text, true_label, pred_label, label_type):
    t = text.lower()
    if label_type == "priority":
        if not any(w in t for w in ["urgent", "asap", "blocking", "immediately", "critical"]):
            return "No explicit urgency keyword in text; priority looks context-dependent"
        return "Mixed urgency cues or overlapping wording across priority levels"
    else:
        if any(w in t for w in ["login", "account", "email", "password", "workspace"]):
            return "Shared account/access terms that overlap with billing or technical tickets"
        return f"Ambiguous phrasing overlapping between '{true_label}' and '{pred_label}'"


def show_top_confusing(model, df, true_col, label_type, top_n=10):
    preds = model.predict(df["text"])
    probs = model.predict_proba(df["text"]).max(axis=1)

    err_df = pd.DataFrame({
        "text": df["text"],
        "true": df[true_col],
        "pred": preds,
        "confidence": probs,
    })

    err_df = err_df[err_df["true"] != err_df["pred"]].copy()
    err_df = err_df.sort_values("confidence", ascending=True).head(top_n)

    print(f"\n=== Top {len(err_df)} Most Confusing {label_type.upper()} Tickets ===")
    for idx, (_, row) in enumerate(err_df.iterrows(), start=1):
        reason = guess_reason(row["text"], row["true"], row["pred"], label_type)
        snippet = row["text"][:95].replace("\n", " ")
        print(
            f"{idx:2d}. True: {row['true']} | Pred: {row['pred']} "
            f"| Conf: {row['confidence']:.2f} | Text: \"{snippet}\"\n"
            f"    -> Guess why: {reason}"
        )


category_model = train_and_evaluate(
    train_df["text"],
    train_df["category"],
    val_df["text"],
    val_df["category"],
    "category",
)

priority_model = train_and_evaluate(
    train_df["text"],
    train_df["priority"],
    val_df["text"],
    val_df["priority"],
    "priority",
)

show_top_confusing(category_model, val_df, "category", "category", top_n=10)
show_top_confusing(priority_model, val_df, "priority", "priority", top_n=10)

joblib.dump(
    {
        "category_model": category_model,
        "priority_model": priority_model,
    },
    "baseline_models.joblib",
)
print("\nSaved baseline models to 'baseline_models.joblib'")