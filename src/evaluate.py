import torch
import torch.nn as nn
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
from model import BreastCancerNet

torch.manual_seed(42)

# --- Data prep (same splits as before) ---
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_test_t = torch.tensor(X_test_s, dtype=torch.float32)

# --- Train final model with best config ---
model = BreastCancerNet(hidden1=32, hidden2=16, dropout=0.2)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(300):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()

# --- Evaluate on test set (ONCE) ---
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    test_preds = (test_outputs.numpy() > 0.5).astype(int).flatten()

nn_accuracy = accuracy_score(y_test, test_preds)
nn_cm = confusion_matrix(y_test, test_preds)

print("=== Neural Network Results ===")
print("Accuracy:", nn_accuracy)
print("Confusion Matrix:\n", nn_cm)
print(classification_report(y_test, test_preds, target_names=data.target_names))

# --- Baseline: Logistic Regression ---
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_s, y_train)
lr_preds = log_reg.predict(X_test_s)
lr_accuracy = accuracy_score(y_test, lr_preds)
lr_cm = confusion_matrix(y_test, lr_preds)

print("\n=== Logistic Regression Baseline ===")
print("Accuracy:", lr_accuracy)
print("Confusion Matrix:\n", lr_cm)

# --- Plot confusion matrix for NN ---
fig, ax = plt.subplots()
im = ax.imshow(nn_cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(data.target_names)
ax.set_yticklabels(data.target_names)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Neural Network Confusion Matrix (Acc: {nn_accuracy:.3f})")
for i in range(2):
    for j in range(2):
        ax.text(j, i, nn_cm[i, j], ha="center", va="center", color="black")
plt.colorbar(im)
plt.savefig("results/confusion_matrix.png")
plt.close()

print(f"\n=== Comparison ===")
print(f"Neural Network Accuracy: {nn_accuracy:.4f}")
print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")