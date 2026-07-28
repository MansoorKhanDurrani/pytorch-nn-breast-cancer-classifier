import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from model import BreastCancerNet

def load_data():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return (torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))


def train_model(lr=0.001, epochs=100, dropout=0.0, weight_decay=0.0, batch_size=None, hidden1=16, hidden2=8, run_name="baseline"):
    torch.manual_seed(42)
    X_train_t, y_train_t, X_val_t, y_val_t = load_data()

   

    model = BreastCancerNet(hidden1=hidden1, hidden2=hidden2, dropout=dropout)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses, val_losses = [], []
    n = X_train_t.shape[0]
    if batch_size is None:
        batch_size = n  # full-batch by default (same as before)

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(n)
        epoch_loss = 0
        for i in range(0, n, batch_size):
            idx = permutation[i:i+batch_size]
            batch_x, batch_y = X_train_t[idx], y_train_t[idx]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)

        train_losses.append(epoch_loss / n)

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t)
            val_losses.append(val_loss.item())

    print(f"[{run_name}] Final - Train Loss: {train_losses[-1]:.4f} - Val Loss: {val_losses[-1]:.4f}")

    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve - {run_name}")
    plt.legend()
    plt.savefig(f"results/loss_{run_name}.png")
    plt.close()

    return train_losses[-1], val_losses[-1]