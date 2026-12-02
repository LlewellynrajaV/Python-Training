from transformers import AutoModel, AutoModelForCausalLM, pipeline

fill_mask_pipe = pipeline("fill-mask", model="bert-base-uncased")

mask_sentences = [
    "Please attach the payment [MASK] before submitting the form.",
    "The backend server crashed because the database [MASK] timed out.",
    "Good communication helps a software [MASK] ship features faster."
]

for sent in mask_sentences:
    preds = fill_mask_pipe(sent, top_k=3)
    print("Sentence:", sent)
    for p in preds:
        print(f"  -> {p['token_str']} (score: {p['score']:.4f})")
print("-" * 50)

gen_pipe = pipeline("text-generation", model="gpt2")
prompt = "Customer support automation helps teams"

for i in range(3):
    out = gen_pipe(
        prompt,
        max_new_tokens=30,
        temperature=0.7,
        do_sample=True,
        num_return_sequences=1
    )
    print(f"Continuation {i + 1}: {out[0]['generated_text']}")
print("-" * 50)

bert_model = AutoModel.from_pretrained("bert-base-uncased")
gpt2_model = AutoModelForCausalLM.from_pretrained("gpt2")

bert_total_params = sum(p.numel() for p in bert_model.parameters())
bert_trainable_params = sum(p.numel() for p in bert_model.parameters() if p.requires_grad)

gpt2_total_params = sum(p.numel() for p in gpt2_model.parameters())
gpt2_trainable_params = sum(p.numel() for p in gpt2_model.parameters() if p.requires_grad)

print(f"bert-base-uncased -> Total params: {bert_total_params:,} | Trainable: {bert_trainable_params:,}")
print(f"gpt2              -> Total params: {gpt2_total_params:,} | Trainable: {gpt2_trainable_params:,}")