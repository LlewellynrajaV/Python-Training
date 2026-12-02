import matplotlib.pyplot as plt
import numpy as np
import torch


def relu(z):
    z = np.asarray(z, dtype=float)
    return np.maximum(0.0, z)


def sigmoid(z):
    z = np.clip(np.asarray(z, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def softmax(z):
    z = np.asarray(z, dtype=float)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred, eps=1e-12):
    """Binary cross-entropy for probabilities in (0, 1)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), eps, 1.0 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))


sm_out = softmax([2.0, 1.0, 0.1])
print("softmax([2.0, 1.0, 0.1]):", np.round(sm_out, 3))

print("Sample MSE:", round(mse([0, 1], [0.2, 0.8]), 4))
print("Sample BCE:", round(cross_entropy([0, 1], [0.2, 0.8]), 4))


w = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(2.0)
b = torch.tensor(0.0, requires_grad=True)
t = torch.tensor(10.0)

loss = (w * x + b - t) ** 2
loss.backward()
print(f"Autograd -> w.grad: {w.grad.item()}, b.grad: {b.grad.item()}")


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)


def train_xor_gd(lr=0.5, epochs=5000, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, 0.5, size=(2, 4))
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0.0, 0.5, size=(4, 1))
    b2 = np.zeros((1, 1))

    losses = []
    n = X.shape[0]

    for _ in range(epochs):
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        losses.append(cross_entropy(Y, y_hat))

        dz2 = (y_hat - Y) / n
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0.0).astype(float)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent step
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return losses, y_hat


losses_05, preds_05 = train_xor_gd(lr=0.5, epochs=5000, seed=42)
losses_001, preds_001 = train_xor_gd(lr=0.01, epochs=5000, seed=42)
losses_5, preds_5 = train_xor_gd(lr=5.0, epochs=5000, seed=42)

print("XOR predictions (lr=0.5):", np.round(preds_05.ravel(), 2))
print("Final BCE loss -> lr=0.5:", round(losses_05[-1], 4),
      "| lr=0.01:", round(losses_001[-1], 4),
      "| lr=5.0:", round(losses_5[-1], 4))


plt.figure(figsize=(8, 4.5))
plt.plot(losses_05, label="lr = 0.5 (converges)")
plt.plot(losses_001, label="lr = 0.01 (slow learning)")
plt.plot(np.clip(losses_5, 0, 15), label="lr = 5.0 (oscillation / divergence)")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("XOR 2-4-1 Training Loss Across Learning Rates")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("task1_xor_loss.png", dpi=150)
plt.show()