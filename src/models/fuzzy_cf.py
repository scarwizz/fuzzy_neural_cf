import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from sklearn.model_selection import train_test_split
from tqdm import trange

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class FuzzyNeuralCF(nn.Module):
    def __init__(self):
        super(FuzzyNeuralCF, self).__init__()
        # 4 inputs → 2 hidden layers → 1 output
        self.model = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()  # output in [0,1]
        )

    def forward(self, x):
        return self.model(x)

def train_fuzzy_cf():
    print("🔹 Loading fuzzy membership matrices...")
    data_path = "data/fuzzy_memberships"
    mu = np.load(f"{data_path}/mu.npy")
    eta = np.load(f"{data_path}/eta.npy")
    nu = np.load(f"{data_path}/nu.npy")
    omega = np.load(f"{data_path}/omega.npy")

    # mu = mu / (mu.max() + 1e-8)
    # eta = eta / (eta.max() + 1e-8)
    # nu = nu / (nu.max() + 1e-8)
    # omega = omega / (omega.max() + 1e-8)

    print("🔹 Loading raw ratings...")
    ratings = np.loadtxt("data/movielens_100k/u.data", delimiter="\t", dtype=int)

    # Build feature and label sets
    X, y = [], []
    for user_id, item_id, rating, _ in ratings:
        F_ui = [mu[user_id-1, item_id-1],
                eta[user_id-1, item_id-1],
                nu[user_id-1, item_id-1],
                omega[user_id-1, item_id-1]]
        X.append(F_ui)
        y.append(rating)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32) / 5.0  # normalize ratings to [0,1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Convert to tensors
    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train).view(-1,1)
    X_test = torch.tensor(X_test)
    y_test = torch.tensor(y_test).view(-1,1)

    model = FuzzyNeuralCF()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-2)
    loss_fn = nn.MSELoss()

    epochs = 50
    for epoch in trange(epochs, desc="Training Fuzzy Neural CF"):
        model.train()
        optimizer.zero_grad()
        preds = model(X_train)
        loss = loss_fn(preds, y_train)
        loss.backward()
        optimizer.step()

        if (epoch+1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_preds = model(X_test)
                val_loss = loss_fn(val_preds, y_test)
            print(f"Epoch {epoch+1}/{epochs} - TrainLoss: {loss.item():.4f}, ValLoss: {val_loss.item():.4f}")

    # Denormalize predictions for final evaluation
    with torch.no_grad():
        preds = model(X_test).numpy().flatten() * 5
        y_true = y_test.numpy().flatten() * 5
        rmse = np.sqrt(np.mean((preds - y_true)**2))
        mae = np.mean(np.abs(preds - y_true))

    print(f"\n✅ Final Evaluation — RMSE: {rmse:.4f}, MAE: {mae:.4f}")

    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/fuzzy_cf_model.pth")
    print("✅ Model saved at results/fuzzy_cf_model.pth")

if __name__ == "__main__":
    train_fuzzy_cf()
