"""
Phase 3: Full Pipeline Hyperparameter Tuning
Tuning BeMF + Fuzzy Membership + Fuzzy Neural CF jointly.
"""

import os, random, numpy as np, torch, csv
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.optim as optim

# ============================================
# 🔒 Reproducibility
# ============================================
SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ============================================
# Bernoulli Matrix Factorization
# ============================================
class BernoulliMF:
    def __init__(self, num_users, num_items, latent_dim=32, lr=0.005, reg=0.01, epochs=30):
        self.num_users, self.num_items = num_users, num_items
        self.latent_dim, self.lr, self.reg, self.epochs = latent_dim, lr, reg, epochs
        self.P = np.random.normal(0, 0.1, (num_users, latent_dim))
        self.Q = np.random.normal(0, 0.1, (num_items, latent_dim))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def train(self, R):
        user_idx, item_idx = np.nonzero(R)
        for _ in range(self.epochs):
            for u, i in zip(user_idx, item_idx):
                r_ui = R[u, i]
                pred = self.sigmoid(np.dot(self.P[u], self.Q[i]))
                error = r_ui - pred
                self.P[u] += self.lr * (error * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (error * self.P[u] - self.reg * self.Q[i])
        return self.P, self.Q


# ============================================
# Fuzzy Neural CF
# ============================================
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


# ============================================
# Helper Functions
# ============================================
def build_matrices():
    """Loads MovieLens and builds a binary preference matrix R"""
    data = np.loadtxt("data/movielens_100k/u.data", delimiter="\t", dtype=int)
    num_users, num_items = 943, 1682
    R = np.zeros((num_users, num_items))
    for u, i, r, _ in data:
        R[u - 1, i - 1] = 1 if r >= 3 else 0
    return R, data

def compute_fuzzy_memberships(P, Q, temp=1.0):
    """Compute μ, η, ν, ω using dot-products normalized by softmax temperature."""
    sim = np.dot(P, Q.T)
    sim = sim / (np.max(sim) + 1e-8)
    exp_sim = np.exp(sim / temp)
    mu = exp_sim / (np.max(exp_sim) + 1e-8)
    eta = 1 - mu
    nu = np.abs(mu - eta)
    omega = 1 - np.maximum.reduce([mu, eta, nu])
    return mu, eta, nu, omega


# ============================================
# Full Training Cycle
# ============================================
def run_one_experiment(latent_dim, bemf_lr, temp, nn_lr, dropout):
    R, ratings = build_matrices()
    bemf = BernoulliMF(R.shape[0], R.shape[1], latent_dim=latent_dim, lr=bemf_lr)
    P, Q = bemf.train(R)
    mu, eta, nu, omega = compute_fuzzy_memberships(P, Q, temp=temp)

    # Build fuzzy features for all rating pairs
    X, y = [], []
    for user_id, item_id, rating, _ in ratings:
        X.append([
            mu[user_id - 1, item_id - 1],
            eta[user_id - 1, item_id - 1],
            nu[user_id - 1, item_id - 1],
            omega[user_id - 1, item_id - 1],
        ])
        y.append(rating)
    X, y = np.array(X, np.float32), (np.array(y, np.float32) - 1.0) / 4.0

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_test = torch.tensor(X_train), torch.tensor(X_test)
    y_train, y_test = torch.tensor(y_train).view(-1, 1), torch.tensor(y_test).view(-1, 1)

    model = FuzzyNeuralCF(dropout)
    opt = optim.Adam(model.parameters(), lr=nn_lr, weight_decay=1e-2)
    loss_fn = nn.MSELoss()

    for _ in range(50):
        model.train(); opt.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).numpy().flatten() * 4 + 1
        y_true = y_test.numpy().flatten() * 4 + 1
        rmse = np.sqrt(np.mean((preds - y_true)**2))
        mae = np.mean(np.abs(preds - y_true))
    return rmse, mae


# ============================================
# Hyperparameter Loop
# ============================================
def run_pipeline_tuning():
    os.makedirs("experiments", exist_ok=True)
    csv_path = "experiments/full_pipeline_results.csv"

    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_id", "latent_dim", "bemf_lr", "temp", "nn_lr", "dropout", "RMSE", "MAE"])

    latent_dims = [32, 64]
    bemf_lrs = [0.005, 0.001]
    temps = [1.0, 2.0]
    nn_lrs = [0.001, 0.0005]
    dropouts = [0.1, 0.2]

    best_rmse, best_cfg = float("inf"), None
    run_id = 1

    for d in latent_dims:
        for blr in bemf_lrs:
            for t in temps:
                for nlr in nn_lrs:
                    for dr in dropouts:
                        print(f"\n🚀 Run #{run_id}: latent_dim={d}, bemf_lr={blr}, temp={t}, nn_lr={nlr}, dropout={dr}")
                        rmse, mae = run_one_experiment(d, blr, t, nlr, dr)
                        print(f"✅ RMSE={rmse:.4f}, MAE={mae:.4f}")

                        with open(csv_path, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([run_id, d, blr, t, nlr, dr, rmse, mae])

                        if rmse < best_rmse:
                            best_rmse, best_cfg = rmse, (d, blr, t, nlr, dr)
                        run_id += 1

    print("\n🏆 Best Configuration:")
    print(f" latent_dim={best_cfg[0]}, bemf_lr={best_cfg[1]}, temp={best_cfg[2]}, nn_lr={best_cfg[3]}, dropout={best_cfg[4]}")
    print(f" RMSE={best_rmse:.4f}")


if __name__ == "__main__":
    run_pipeline_tuning()
