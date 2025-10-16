import torch, torch.nn as nn, torch.optim as optim, numpy as np
from tqdm import trange
from sklearn.model_selection import train_test_split
import random, os

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Gaussian fuzzy membership (nonlinear)
def gaussian_membership(P, Q, sigma=0.5):
    dist = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=-1)
    mu = np.exp(-np.square(dist) / (2 * sigma ** 2))
    eta = 1 - mu
    nu = np.abs(mu - eta)
    omega = 1 - np.maximum.reduce([mu, eta, nu])
    return mu, eta, nu, omega


class FuzzyNeuralCF(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


def train_improved_fuzzy_cf():
    print("🔹 Loading fuzzy membership matrices (Gaussian)...")
    mu = np.load("data/fuzzy_memberships/mu.npy")
    eta = np.load("data/fuzzy_memberships/eta.npy")
    nu = np.load("data/fuzzy_memberships/nu.npy")
    omega = np.load("data/fuzzy_memberships/omega.npy")

    print("🔹 Loading MovieLens data...")
    ratings = np.loadtxt("data/movielens_100k/u.data", delimiter="\t", dtype=int)

    X, y = [], []
    for u, i, r, _ in ratings:
        X.append([mu[u-1, i-1], eta[u-1, i-1], nu[u-1, i-1], omega[u-1, i-1]])
        y.append(r)
    X, y = np.array(X, np.float32), np.array(y, np.float32) / 5.0

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, y_train = torch.tensor(X_train).to(device), torch.tensor(y_train).view(-1,1).to(device)
    X_test, y_test = torch.tensor(X_test).to(device), torch.tensor(y_test).view(-1,1).to(device)

    model = FuzzyNeuralCF(dropout=0.3).to(device)
    opt = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.8)
    loss_fn = nn.SmoothL1Loss()  # Huber Loss

    epochs = 200
    for epoch in trange(epochs, desc="Training Improved Fuzzy CF"):
        model.train()
        opt.zero_grad()
        preds = model(X_train)
        loss = loss_fn(preds, y_train)
        loss.backward()
        opt.step()
        scheduler.step()

        if (epoch+1) % 20 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_test), y_test)
            print(f"Epoch {epoch+1}/{epochs} - TrainLoss: {loss.item():.4f}, ValLoss: {val_loss.item():.4f}")

    with torch.no_grad():
        preds = model(X_test).cpu().numpy().flatten() * 5
        y_true = y_test.cpu().numpy().flatten() * 5
        rmse = np.sqrt(np.mean((preds - y_true)**2))
        mae = np.mean(np.abs(preds - y_true))

    print(f"\n✅ Final Evaluation — RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/fuzzy_cf_v2_model.pth")


if __name__ == "__main__":
    train_improved_fuzzy_cf()
