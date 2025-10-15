import numpy as np
import os
from bemf import BernoulliMF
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





def train_all_bemf():
    data_path = "data/processed"
    M = np.load(f"{data_path}/M.npy")
    H = np.load(f"{data_path}/H.npy")
    N = np.load(f"{data_path}/N.npy")
    O = np.load(f"{data_path}/O.npy")

    num_users, num_items = M.shape

    matrices = {'M': M, 'H': H, 'N': N, 'O': O}
    os.makedirs("data/bemf_models", exist_ok=True)

    for name, mat in matrices.items():
        print(f"\n🧩 Training BeMF for matrix {name}")
        model = BernoulliMF(num_users, num_items, latent_dim=32, lr=0.005, reg=0.01, epochs=50)
        P, Q = model.train(mat)
        np.save(f"data/bemf_models/P_{name}.npy", P)
        np.save(f"data/bemf_models/Q_{name}.npy", Q)
        print(f"✅ Saved latent factors for {name}")

if __name__ == "__main__":
    train_all_bemf()
