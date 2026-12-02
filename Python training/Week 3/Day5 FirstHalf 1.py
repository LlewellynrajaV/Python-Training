import random
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_PATH = "support_tickets.csv"  


def create_sample_dataset(output_path, n_rows=750, seed=42):
    rng = random.Random(seed)

    templates = {
        "billing": [
            "charged twice on my invoice this month",
            "need a refund for duplicate subscription payment",
            "credit card payment failed at checkout",
            "unable to download tax invoice for last quarter",
            "wrong plan amount billed to my account",
            "auto renewal charged after I cancelled",
            "requesting an itemized receipt for accounting",
        ],
        "technical": [
            "app crashes immediately after opening on mobile",
            "cannot login even after resetting password",
            "api returning 500 error on webhook requests",
            "dashboard charts are not loading properly",
            "file export gets stuck at 80 percent",
            "syncing data takes too long and times out",
            "session logs out unexpectedly every few minutes",
        ],
        "account": [
            "want to update registered email address",
            "need to add two factor authentication",
            "team member invite link expired",
            "looking to deactivate my user profile",
            "permissions missing for workspace settings",
            "unable to transfer account ownership to colleague",
            "authenticator app reset needed for my login",
        ],
        "feature_request": [
            "please add dark mode to the web portal",
            "would love bulk csv import for tickets",
            "can we get slack notifications for alerts",
            "requesting custom date range in reports",
            "add keyboard shortcuts for faster navigation",
            "support for sso login on pro workspace",
            "allow exporting filtered table views to pdf",
        ],
    }

    openers = [
        "hi support,",
        "hello team,",
        "quick question:",
        "need help -",
        "heads up:",
        "support request:",
    ]
    closers = [
        "please check when convenient",
        "happened again today",
        "blocking our workflow right now",
        "tried refreshing and still same",
        "let me know what you need",
        "seeing this on chrome and edge",
    ]

    priorities = ["low", "medium", "high", "urgent"]
    categories = list(templates.keys())

    unique_texts = set()
    target_unique = n_rows + 150  
    counter = 1001

    while len(unique_texts) < target_unique:
        cat = rng.choice(categories)
        base = rng.choice(templates[cat])
        opener = rng.choice(openers)
        closer = rng.choice(closers)
        ref_id = f"#{counter}"
        counter += 1

        variant = rng.choice([
            f"{opener} {base} ({ref_id}) - {closer}",
            f"{base} [{ref_id}], {closer}",
            f"{opener} {base}. {closer} (ref {ref_id})",
        ])
        unique_texts.add(variant.lower().strip())

    texts_list = list(unique_texts)[:n_rows]
    rng.shuffle(texts_list)

    pairs = [(cat, prio) for cat in categories for prio in priorities]
    rows = []
    for idx, text in enumerate(texts_list):
        if idx < len(pairs) * 3:
            cat, prio = pairs[idx % len(pairs)]
        else:
            cat = rng.choice(categories)
            prio = rng.choices(priorities, weights=[0.28, 0.34, 0.25, 0.13], k=1)[0]
        rows.append({"text": text, "category": cat, "priority": prio})

    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Created sample dataset at '{output_path}' with {n_rows} unique rows.")


create_sample_dataset(INPUT_PATH, n_rows=750)

df = pd.read_csv(INPUT_PATH)
raw_count = len(df)

df["text"] = df["text"].astype(str).str.lower().str.strip()
df["category"] = df["category"].astype(str).str.strip()
df["priority"] = df["priority"].astype(str).str.strip()

df = df.dropna(subset=["text", "category", "priority"])
df = df[df["text"].str.len() > 0]
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

print(f"\nRaw rows: {raw_count} | Cleaned rows: {len(df)}")
if len(df) < 500:
    print("Warning: Dataset has fewer than 500 cleaned rows.")

print("\n=== Category Counts ===")
print(df["category"].value_counts())

print("\n=== Priority Counts ===")
print(df["priority"].value_counts())

strat_key = df["category"] + "__" + df["priority"]

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=strat_key,
)

temp_strat_key = temp_df["category"] + "__" + temp_df["priority"]
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,  
    random_state=42,
    stratify=temp_strat_key,
)

train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

print(f"\nSaved splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")