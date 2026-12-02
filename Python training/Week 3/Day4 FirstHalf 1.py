from transformers import AutoTokenizer, pipeline

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

sentences = [
    "Customer support helped resolve my login issue quickly.",
    "The monthly invoice shows an unexpected charge.",
    "Our team is testing pretrained transformer models."
]

encoded = tokenizer(sentences, padding=True, truncation=True)

for sent, ids, mask in zip(sentences, encoded["input_ids"], encoded["attention_mask"]):
    tokens = tokenizer.convert_ids_to_tokens(ids)
    print("Sentence:      ", sent)
    print("Tokens:        ", tokens)
    print("input_ids:     ", ids)
    print("attention_mask:", mask)
    print("-" * 50)

rare_word = "unbelievablezzzz"
rare_tokens = tokenizer.tokenize(rare_word)
print("Rare word:", rare_word)
print("Sub-word tokens:", rare_tokens)
print("-" * 50)

sentiment_pipe = pipeline("sentiment-analysis")
sentiment_sentences = [
    "The new dashboard is super fast and easy to use!",
    "My account got locked and nobody replied yet.",
    "The payment went through without any problem.",
    "This update broke the export feature.",
    "Average experience, nothing special."
]

sentiment_results = sentiment_pipe(sentiment_sentences)
for sent, res in zip(sentiment_sentences, sentiment_results):
    print(f"{sent} -> Label: {res['label']}, Score: {res['score']:.4f}")
print("-" * 50)

ner_pipe = pipeline("ner", aggregation_strategy="simple")
ner_text = "Ravi from Yoho Technologies paid Rs. 45000 in Chennai on 12 March"
entities = ner_pipe(ner_text)

print("NER Entities:")
for ent in entities:
    print(
        f"  Entity: {ent['word']} | Group: {ent['entity_group']} | Score: {ent['score']:.4f}"
    )
print("-" * 50)

zero_shot_pipe = pipeline("zero-shot-classification")
ticket = "I cannot reset my password and my two-factor authentication code is not working."
candidate_labels = ["Billing", "Technical", "Account"]

zs_result = zero_shot_pipe(ticket, candidate_labels=candidate_labels)
print("Ticket:", ticket)
for label, score in zip(zs_result["labels"], zs_result["scores"]):
    print(f"  {label}: {score:.4f}")