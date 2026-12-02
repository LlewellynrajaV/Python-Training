import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split


def build_customer_feedback_dataset():
    """Creates a balanced 360-row short customer feedback dataset (3 classes)."""
    positive_templates = [
        "Love the fast delivery and helpful support team",
        "Great product quality, works smoothly every single day",
        "Super easy setup and very responsive customer service",
        "Awesome value for money, will definitely buy again",
        "Clean design and intuitive interface, very happy",
        "Quick refund process and polite agents",
        "Battery life easily lasts all day as promised",
        "Everything arrived well packed and ahead of schedule",
        "Best experience I have had with this brand so far",
        "Reliable performance with zero issues this week",
    ]
    negative_templates = [
        "App crashes every time I try to check out",
        "Late delivery and no clear tracking updates",
        "Poor build quality, stopped working after two days",
        "Support agent was unhelpful and closed my ticket",
        "Charged twice on my card for a single order",
        "Confusing menu and frequent login errors",
        "Item arrived damaged and return pickup failed",
        "Terrible battery drain after the latest update",
        "Subscription billing is misleading and hard to cancel",
        "Slow response times when urgent help is needed",
    ]
    neutral_templates = [
        "Package arrived today, will test it over the weekend",
        "Standard features, nothing special compared to others",
        "Updated to the new version and checking changes",
        "Order status shows packed at the local hub",
        "Average experience so far, still evaluating options",
        "Received the invoice by email this morning",
        "Default settings are fine for basic daily tasks",
        "Support asked for screenshots to review the issue",
        "Delivery window is set between two and five pm",
        "Pricing matches what was listed on the page",
    ]

    rows = []
    for idx in range(12):
        suffix = "" if idx == 0 else f" (#{idx + 1})"
        for text in positive_templates:
            rows.append({"text": f"{text}{suffix}", "label": "positive"})
        for text in negative_templates:
            rows.append({"text": f"{text}{suffix}", "label": "negative"})
        for text in neutral_templates:
            rows.append({"text": f"{text}{suffix}", "label": "neutral"})

    return pd.DataFrame(rows)


def preprocess_text(text):
    """Lowercases, strips punctuation/non-alphanumeric chars, and tokenises."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [tok for tok in text.split() if tok]
    return tokens


def load_glove_vectors(model_name="glove-wiki-gigaword-50"):
    """Loads pretrained word vectors via gensim.downloader."""
    import gensim.downloader as api

    print(f"Loading embeddings: {model_name} ...")
    return api.load(model_name)


def sentence_to_avg_vector(tokens, kv, dim=50):
    """Averages pretrained word vectors for tokens present in kv."""
    vectors = [kv[tok] for tok in tokens if tok in kv]
    if not vectors:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def main():
    df = build_customer_feedback_dataset()
    assert len(df) >= 300, f"Expected >= 300 rows, got {len(df)}"

    df["tokens"] = df["text"].apply(preprocess_text)
    df["clean_text"] = df["tokens"].apply(lambda toks: " ".join(toks))

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        stratify=df["label"],
        random_state=42,
    )

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_train_tfidf = tfidf.fit_transform(X_train_txt)
    X_test_tfidf = tfidf.transform(X_test_txt)

    clf_tfidf = LogisticRegression(max_iter=1000, random_state=42)
    clf_tfidf.fit(X_train_tfidf, y_train)

    y_pred_tfidf = clf_tfidf.predict(X_test_tfidf)
    tfidf_acc = accuracy_score(y_test, y_pred_tfidf)
    tfidf_macro_f1 = f1_score(y_test, y_pred_tfidf, average="macro")
    cm = confusion_matrix(y_test, y_pred_tfidf, labels=clf_tfidf.classes_)

    print("=== TF-IDF + LogisticRegression Baseline ===")
    print(f"Accuracy : {tfidf_acc:.4f}")
    print(f"Macro F1 : {tfidf_macro_f1:.4f}")
    print("Classes  :", list(clf_tfidf.classes_))
    print("Confusion Matrix:\n", cm)

    feature_names = np.array(tfidf.get_feature_names_out())
    print("\n=== Top 10 Words per Class (by LogisticRegression weight) ===")
    for class_idx, class_label in enumerate(clf_tfidf.classes_):
        weights = clf_tfidf.coef_[class_idx]
        top_indices = np.argsort(weights)[::-1][:10]
        top_words = [(feature_names[i], round(float(weights[i]), 3)) for i in top_indices]
        print(f"{class_label}: {top_words}")

    kv = load_glove_vectors("glove-wiki-gigaword-50")
    emb_dim = kv.vector_size

    print("\n=== GloVe Nearest Neighbors & Analogy ===")
    for word in ["delivery", "support"]:
        if word in kv:
            neighbors = kv.most_similar(word, topn=5)
            print(f"Top 5 nearest to '{word}': {[w for w, _ in neighbors]}")

    analogy_top = kv.most_similar(positive=["king", "woman"], negative=["man"], topn=5)
    print("king - man + woman -> top candidates:", analogy_top)
    print("Top analogy match:", analogy_top[0][0])

    train_tokens = [preprocess_text(t) for t in X_train_txt]
    test_tokens = [preprocess_text(t) for t in X_test_txt]

    X_train_emb = np.vstack([sentence_to_avg_vector(toks, kv, emb_dim) for toks in train_tokens])
    X_test_emb = np.vstack([sentence_to_avg_vector(toks, kv, emb_dim) for toks in test_tokens])

    clf_emb = LogisticRegression(max_iter=1000, random_state=42)
    clf_emb.fit(X_train_emb, y_train)

    y_pred_emb = clf_emb.predict(X_test_emb)
    emb_acc = accuracy_score(y_test, y_pred_emb)
    emb_macro_f1 = f1_score(y_test, y_pred_emb, average="macro")

    print("\n=== Feature Comparison (Same Split) ===")
    print(f"TF-IDF Avg Word Vectors -> Acc: {tfidf_acc:.4f}, Macro F1: {tfidf_macro_f1:.4f}")
    print(f"GloVe Avg Word Vectors  -> Acc: {emb_acc:.4f}, Macro F1: {emb_macro_f1:.4f}")

if __name__ == "__main__":
    main()