"""
Automated hyperparameter tuning for Fuzzy Neural Collaborative Filtering.
Each run trains a small model, evaluates RMSE/MAE, and logs results to CSV.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random, os, csv
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ==========================
# 🔒 Reproducibility setup
# ==========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# -----------------------------------------------------
#  Model Definition (with flexible dropout)
# -----------------------------------------------------
class FuzzyNeuralCF(nn.Module):
    def __init__(self, dropout=0.2):
        super(FuzzyNeuralCF, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


# -----------------------------------------------------
#  Training Function
# -----------------------------------------------------
def train_one_run(lr, dropout, epochs=100):
    data_path = "data/fuzzy_memberships"
    mu = np.load(f"{data_path}/mu.npy")
    eta = np.load(f"{data_path}/eta.npy")
    nu = np.load(f"{data_path}/nu.npy")
    omega = np.load(f"{data_path}/omega.npy")

    # Normalize fuzzy memberships
    for mat in [mu, eta, nu, omega]:
        mat /= (mat.max() + 1e-8)

    # Load MovieLens ratings
    ratings = np.loadtxt("data/movielens_100k/u.data", delimiter="\t", dtype=int)
    X, y = [], []
    for user_id, item_id, rating, _ in ratings:
        X.append([
            mu[user_id-1, item_id-1],
            eta[user_id-1, item_id-1],
            nu[user_id-1, item_id-1],
            omega[user_id-1, item_id-1]
        ])
        y.append(rating)

    X = np.array(X, dtype=np.float32)
    y = (np.array(y, dtype=np.float32) - 1.0) / 4.0  # scale [1,5] → [0,1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_test = torch.tensor(X_train), torch.tensor(X_test)
    y_train, y_test = torch.tensor(y_train).view(-1,1), torch.tensor(y_test).view(-1,1)

    model = FuzzyNeuralCF(dropout)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).numpy().flatten() * 4 + 1
        y_true = y_test.numpy().flatten() * 4 + 1
        rmse = np.sqrt(np.mean((preds - y_true)**2))
        mae = np.mean(np.abs(preds - y_true))
    return rmse, mae


# -----------------------------------------------------
#  Experiment Runner
# -----------------------------------------------------
def run_experiments():
    os.makedirs("experiments", exist_ok=True)
    csv_path = "experiments/experiments_log.csv"

    # Create CSV header if not exists
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_id", "lr", "dropout", "epochs", "RMSE", "MAE"])

    learning_rates = [0.001, 0.0005, 0.0001]
    dropouts = [0.1, 0.2, 0.3]
    epochs = 100

    run_id = 1
    best_rmse, best_config = float("inf"), None

    for lr in learning_rates:
        for dr in dropouts:
            print(f"\n🚀 Running experiment #{run_id} → lr={lr}, dropout={dr}")
            rmse, mae = train_one_run(lr, dr, epochs)
            print(f"✅ RMSE={rmse:.4f}, MAE={mae:.4f}")

            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([run_id, lr, dr, epochs, rmse, mae])

            if rmse < best_rmse:
                best_rmse = rmse
                best_config = (lr, dr)

            run_id += 1

    print("\n🏆 Best configuration:")
    print(f"   → lr={best_config[0]}, dropout={best_config[1]}, RMSE={best_rmse:.4f}")


if __name__ == "__main__":
    run_experiments()
