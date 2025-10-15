import numpy as np
from tqdm import trange
import torch
import random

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





class BernoulliMF:
    def __init__(self, num_users, num_items, latent_dim=16, lr=0.005, reg=0.01, epochs=50):
        self.num_users = num_users
        self.num_items = num_items
        self.latent_dim = latent_dim
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.P = np.random.normal(0, 0.1, (num_users, latent_dim))
        self.Q = np.random.normal(0, 0.1, (num_items, latent_dim))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def train(self, R):
        # Get indices of non-zero entries
        user_idx, item_idx = np.nonzero(R)
        for epoch in trange(self.epochs, desc="Training BeMF"):
            for u, i in zip(user_idx, item_idx):
                r_ui = R[u, i]
                pred = self.sigmoid(np.dot(self.P[u], self.Q[i]))
                error = r_ui - pred

                # Gradient updates
                self.P[u] += self.lr * (error * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (error * self.P[u] - self.reg * self.Q[i])

        return self.P, self.Q
