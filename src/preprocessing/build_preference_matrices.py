import pandas as pd
import numpy as np
import os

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


def build_preference_matrices(data_path: str, f: int = 100):
    ratings = pd.read_csv(
        data_path, sep='\t',
        names=['user_id', 'item_id', 'rating', 'timestamp']
    )

    num_users = ratings['user_id'].max()
    num_items = ratings['item_id'].max()
    R = np.full((num_users, num_items), np.nan)

    for row in ratings.itertuples(index=False):
        R[row.user_id - 1, row.item_id - 1] = row.rating

    M = np.zeros_like(R, dtype=int)
    H = np.zeros_like(R, dtype=int)
    N = np.zeros_like(R, dtype=int)
    O = np.zeros_like(R, dtype=int)

    M[R > 3] = 1
    H[R == 3] = 1
    N[(R < 3) & (~np.isnan(R))] = 1

    # refusal matrix
    for user in range(num_users):
        unrated = np.where(np.isnan(R[user]))[0]
        if len(unrated) > f:
            chosen = np.random.choice(unrated, f, replace=False)
            O[user, chosen] = 1
            M[user, chosen] = H[user, chosen] = N[user, chosen] = 0

    return M, H, N, O

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    M, H, N, O = build_preference_matrices("data/movielens_100k/u.data")
    np.save("data/processed/M.npy", M)
    np.save("data/processed/H.npy", H)
    np.save("data/processed/N.npy", N)
    np.save("data/processed/O.npy", O)
    print("✅ Preference matrices saved in data/processed/")
