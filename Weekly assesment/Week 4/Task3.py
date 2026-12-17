import matplotlib.pyplot as plt
import numpy as np
from transformers import pipeline

rng = np.random.default_rng(42)


def softmax_rows(x: np.ndarray) -> np.ndarray:
    x_shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


seq_len, d_model, d_k = 4, 8, 4
X = rng.normal(size=(seq_len, d_model))
W_q = rng.normal(scale=0.5, size=(d_model, d_k))
W_k = rng.normal(scale=0.5, size=(d_model, d_k))
W_v = rng.normal(scale=0.5, size=(d_model, d_k))

Q, K, V = X @ W_q, X @ W_k, X @ W_v
scores = (Q @ K.T) / np.sqrt(d_k)
attn_weights = softmax_rows(scores)
single_head_out = attn_weights @ V

print("4x4 Attention Matrix:\n", np.round(attn_weights, 4))
print("Row sums:\n", np.round(attn_weights.sum(axis=-1), 6))

W_q2, W_k2, W_v2 = [rng.normal(scale=0.5, size=(d_model, d_k)) for _ in range(3)]
attn_weights_2 = softmax_rows(((X @ W_q2) @ (X @ W_k2).T) / np.sqrt(d_k))
head_2_out = attn_weights_2 @ (X @ W_v2)

concat_heads = np.concatenate([single_head_out, head_2_out], axis=-1)  # (4, 8)
W_o = rng.normal(scale=0.5, size=(2 * d_k, d_model))
mha_out = concat_heads @ W_o
print("Multi-head output shape:", mha_out.shape)

positions = np.arange(10)[:, np.newaxis]
dims = np.arange(8)[np.newaxis, :]
angles = positions / np.power(10000.0, (2 * (dims // 2)) / 8)
pe = np.zeros((10, 8))
pe[:, 0::2] = np.sin(angles[:, 0::2])
pe[:, 1::2] = np.cos(angles[:, 1::2])

plt.figure(figsize=(8, 4))
plt.imshow(pe, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Encoding Value")
plt.xlabel("Dimension (0..7)")
plt.ylabel("Position (0..9)")
plt.title("Sinusoidal Positional Encoding (10 x 8)")
plt.tight_layout()
plt.savefig("Task3_positional_encoding.png", dpi=150)
plt.close()


fill_mask = pipeline("fill-mask", model="bert-base-uncased")
print("BERT fill-mask:", fill_mask("Transformers use [MASK] attention to process tokens.")[0]["sequence"])

text_gen = pipeline("text-generation", model="gpt2")
print("GPT-2 generation:", text_gen("In natural language processing,", max_new_tokens=25, do_sample=False)[0]["generated_text"])