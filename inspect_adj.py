import scipy.sparse as sp
import os

data_dir = "data/processed/amazon"
adj_path = os.path.join(data_dir, "adj_mat.npz")

if os.path.exists(adj_path):
    print(f"Loading {adj_path}...")
    adj = sp.load_npz(adj_path)
    print(f"Shape: {adj.shape}")
    print(f"NNZ: {adj.nnz}")
else:
    print("File not found.")
