import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CsvDataset(Dataset):
    """PyTorch Dataset for tabular feature arrays/DataFrames and targets."""

    def __init__(self, features, targets):
        if hasattr(features, "to_numpy"):
            features = features.to_numpy()
        if hasattr(targets, "to_numpy"):
            targets = targets.to_numpy()

        self.X = np.asarray(features, dtype=np.float32)
        self.y = np.asarray(targets, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])


class MLP(nn.Module):
    """Tabular MLP using Linear, BatchNorm1d, ReLU, and Dropout."""

    def __init__(self, in_features, hidden_dim=32, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


def evaluate_binary_classifier(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            total_loss += loss.item() * x_batch.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data = load_breast_cancer()
    X_raw, y_raw = data.data, data.target

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_raw,
        y_raw,
        test_size=0.2,
        stratify=y_raw,
        random_state=42,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)

    train_dataset = CsvDataset(X_train_scaled, y_train)
    val_dataset = CsvDataset(X_val_scaled, y_val)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    in_features = X_train_scaled.shape[1]
    model = MLP(in_features=in_features, hidden_dim=32, dropout_p=0.2).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {param_count:,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 40
    patience = 8
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * x_batch.size(0)

        train_loss = running_train_loss / len(train_dataset)
        val_loss, val_acc = evaluate_binary_classifier(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        improved = (val_acc > best_val_acc) or (
            np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    print(f"Best Val Accuracy: {best_val_acc:.4f} at epoch {best_epoch}")

    checkpoint_path = "best_mlp_breast_cancer.pt"
    torch.save(best_state_dict, checkpoint_path)

    reloaded_model = MLP(in_features=in_features, hidden_dim=32, dropout_p=0.2).to(device)
    reloaded_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reloaded_model.load_state_dict(reloaded_state)
    reloaded_model.eval()

    _, reloaded_val_acc = evaluate_binary_classifier(
        reloaded_model, val_loader, criterion, device
    )
    print(f"Reloaded model val accuracy (eval mode): {reloaded_val_acc:.4f}")
    assert np.isclose(best_val_acc, reloaded_val_acc), "Accuracy mismatch after reload!"

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_scaled, y_train)
    val_preds_lr = clf.predict(X_val_scaled)
    lr_val_acc = accuracy_score(y_val, val_preds_lr)
    print(f"LogisticRegression val accuracy: {lr_val_acc:.4f}")

if __name__ == "__main__":
    main()