import json
import pandas as pd
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

texts = {
    "sentence": "Customer billing failed after the card expired yesterday.",
    "paragraph": (
        "Our support team triages incoming tickets into billing, technical, and "
        "account queues. High-priority outages are escalated immediately while "
        "routine questions are answered using verified knowledge base articles."
    ),
    "page": ("This is a sample documentation page covering setup and troubleshooting. " * 45).strip(),
    "json": json.dumps({
        "ticket_id": "TCK-1042",
        "category": "Technical",
        "priority": "High",
        "tags": ["timeout", "api", "retry"]
    }, indent=2),
    "tamil_sentence": "வாடிக்கையாளர் சேவை குழு இன்று காலை முதல் செயல்படுகிறது.",
}


def estimate_cost(input_tokens: int, output_tokens: int, price_in: float, price_out: float) -> float:
    """Calculate cost in USD given prices per 1M tokens."""
    return (input_tokens / 1_000_000) * price_in + (output_tokens / 1_000_000) * price_out


rows = []
for name, text in texts.items():
    words = len(text.split())
    tokens = len(enc.encode(text))
    words_per_token = round(words / tokens, 3) if tokens else 0.0
    rows.append({
        "text_type": name,
        "words": words,
        "tokens": tokens,
        "words_per_token": words_per_token,
        "fits_8k": tokens <= 8192,
        "fits_128k": tokens <= 131072,
    })


df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv("task1_token_counts.csv", index=False)

monthly_chats = 1000 * 30
total_in = monthly_chats * 1500
total_out = monthly_chats * 400

sample_cost = estimate_cost(total_in, total_out, price_in=1.00, price_out=4.00)
print(f"\nMonthly tokens -> Input: {total_in:,}, Output: {total_out:,}")
print(f"Sample monthly cost (@ $1/$4 per 1M): ${sample_cost:.2f}")
