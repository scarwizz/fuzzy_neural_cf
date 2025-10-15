import numpy as np
import os



def compute_fuzzy_memberships():
    print("🔹 Loading latent feature matrices...")
    data_path = "data/bemf_models"

    # Load all P and Q matrices
    P_M = np.load(f"{data_path}/P_M.npy")
    Q_M = np.load(f"{data_path}/Q_M.npy")
    P_H = np.load(f"{data_path}/P_H.npy")
    Q_H = np.load(f"{data_path}/Q_H.npy")
    P_N = np.load(f"{data_path}/P_N.npy")
    Q_N = np.load(f"{data_path}/Q_N.npy")
    P_O = np.load(f"{data_path}/P_O.npy")
    Q_O = np.load(f"{data_path}/Q_O.npy")

    # Compute interaction strengths
    print("🔹 Computing dot products...")
    S_M = np.dot(P_M, Q_M.T)
    S_H = np.dot(P_H, Q_H.T)
    S_N = np.dot(P_N, Q_N.T)
    S_O = np.dot(P_O, Q_O.T)

    # Stack into 3D tensor: (num_users, num_items, 4)
    scores = np.stack([S_M, S_H, S_N, S_O], axis=2)

    # Apply softmax normalization across the 4 preference types
    print("🔹 Applying softmax normalization...")
    exp_scores = np.exp(scores - np.max(scores, axis=2, keepdims=True))
    fuzzy = exp_scores / np.sum(exp_scores, axis=2, keepdims=True)

    # Split into four fuzzy membership matrices
    μ = fuzzy[:, :, 0]   # positive
    η = fuzzy[:, :, 1]   # neutral
    ν = fuzzy[:, :, 2]   # negative
    ω = fuzzy[:, :, 3]   # refusal

    os.makedirs("data/fuzzy_memberships", exist_ok=True)
    np.save("data/fuzzy_memberships/mu.npy", μ)
    np.save("data/fuzzy_memberships/eta.npy", η)
    np.save("data/fuzzy_memberships/nu.npy", ν)
    np.save("data/fuzzy_memberships/omega.npy", ω)

    print("✅ Saved fuzzy membership matrices in data/fuzzy_memberships/")

if __name__ == "__main__":
    compute_fuzzy_memberships()
