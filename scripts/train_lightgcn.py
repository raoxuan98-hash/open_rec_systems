import os
import pickle
import numpy as np
import scipy.sparse as sp
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import LightGCN
from tqdm import tqdm
import torch.nn.functional as F
import time
import argparse

# Configuration
DATA_DIR = "data/processed/amazon" 
BATCH_SIZE = 2048
EMBEDDING_DIM = 64
N_LAYERS = 3
LR = 0.001
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K = [10, 20]
LAMBDA = 1e-4 # Regularization parameter

def load_data(data_dir):
    print(f"Loading data from {data_dir}...")
    
    # Try different paths if default doesn't work
    if not os.path.exists(data_dir):
        # Fallback to pytorch_reco/data/processed
        data_dir = "pytorch_reco/data/processed"
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found. Please run feature_eng.py first.")

    with open(os.path.join(data_dir, 'train_data.pkl'), 'rb') as f:
        train_data = pickle.load(f)
    with open(os.path.join(data_dir, 'val_data.pkl'), 'rb') as f:
        val_data = pickle.load(f)
    with open(os.path.join(data_dir, 'test_data.pkl'), 'rb') as f:
        test_data = pickle.load(f)
    
    # Load adjacency matrix
    adj_mat = sp.load_npz(os.path.join(data_dir, 'adj_mat.npz'))
    
    return train_data, val_data, test_data, adj_mat

class LightGCNDataset(Dataset):
    def __init__(self, adj_mat, num_items, num_users):
        self.num_items = num_items
        self.num_users = num_users
        
        # Pre-process for fast sampling
        # adj_mat is COO
        self.users = adj_mat.row
        self.pos_items = adj_mat.col
        
        # Convert to set for O(1) lookup during negative sampling
        self.train_user_set = {}
        # This loop might be slow if millions of interactions, but usually fine for <10M
        print("Building user interaction sets...")
        for u, i in zip(self.users, self.pos_items):
            if u not in self.train_user_set:
                self.train_user_set[u] = set()
            self.train_user_set[u].add(i)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        user = self.users[idx]
        pos_item = self.pos_items[idx]
        
        # Negative Sampling
        while True:
            neg_item = np.random.randint(0, self.num_items)
            if neg_item not in self.train_user_set[user]:
                break
             
        return user, pos_item, neg_item

def build_normalized_adj(adj_mat, num_users, num_items):
    print("Building normalized adjacency matrix...")
    # Create [0, R; R.T, 0]
    R = adj_mat.tocoo()
    
    # Rows: users then items
    # Cols: items then users (shifted by num_users)
    
    # Top right block: R (rows: user, cols: num_users + item)
    row_top = R.row
    col_top = num_users + R.col
    
    # Bottom left block: R.T (rows: num_users + item, cols: user)
    row_bot = num_users + R.col
    col_bot = R.row
    
    rows = np.concatenate([row_top, row_bot])
    cols = np.concatenate([col_top, col_bot])
    data = np.ones_like(rows)
    
    # Shape: (num_users + num_items, num_users + num_items)
    A = sp.coo_matrix((data, (rows, cols)), shape=(num_users + num_items, num_users + num_items))
    
    # Normalize: D^{-1/2} A D^{-1/2}
    rowsum = np.array(A.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    
    norm_adj = d_mat_inv_sqrt.dot(A).dot(d_mat_inv_sqrt)
    
    # Convert to sparse tensor
    norm_adj = norm_adj.tocoo()
    indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
    values = torch.from_numpy(norm_adj.data.astype(np.float32))
    shape = torch.Size(norm_adj.shape)
    
    return torch.sparse_coo_tensor(indices, values, shape)

def evaluate(model, adj_norm, eval_data, mask_items, num_items, k_list=[10, 20], dry_run=False):
    model.eval()
    
    ndcg_sum = {k: 0.0 for k in k_list}
    hit_sum = {k: 0.0 for k in k_list}
    num_users = 0
    
    steps = 0
    with torch.no_grad():
        # Get all embeddings
        users_emb, items_emb = model.forward(adj_norm)
        
        for entry in eval_data:
            u_idx = entry['user_idx']
            target_item = entry['target']
            
            # Skip if user index is out of bounds (safety check)
            if u_idx >= users_emb.shape[0]:
                continue
                
            u_emb = users_emb[u_idx].unsqueeze(0) # [1, dim]
            
            # Compute scores for all items
            scores = torch.mm(u_emb, items_emb.t()).squeeze() # [num_items]
            
            # Mask items
            if u_idx in mask_items:
                # Convert set to list for indexing
                masked_indices = list(mask_items[u_idx])
                # Ensure indices are valid
                masked_indices = [i for i in masked_indices if i < num_items]
                if masked_indices:
                    scores[masked_indices] = -float('inf')
            
            # Get Top K
            max_k = max(k_list)
            # Use topk
            _, topk_indices = torch.topk(scores, max_k)
            topk_indices = topk_indices.cpu().numpy()
            
            for k in k_list:
                pred_list = topk_indices[:k]
                if target_item in pred_list:
                    hit_sum[k] += 1
                    # NDCG
                    rank = np.where(pred_list == target_item)[0][0]
                    ndcg_sum[k] += 1.0 / np.log2(rank + 2)
            
            num_users += 1
            
            steps += 1
            if dry_run and steps >= 10:
                break
            
    metrics = {}
    if num_users > 0:
        for k in k_list:
            metrics[f'NDCG@{k}'] = ndcg_sum[k] / num_users
            metrics[f'Hit@{k}'] = hit_sum[k] / num_users
        
    return metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Run simple test with few batches')
    args = parser.parse_args()
    
    print(f"Device: {DEVICE}")
    print(f"Dry Run: {args.dry_run}")
    
    # 1. Load Data
    train_data, val_data, test_data, adj_mat = load_data(DATA_DIR)
    
    num_users, num_items = adj_mat.shape
    print(f"Data Loaded. Users: {num_users}, Items: {num_items}")
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # 2. Prepare Dataset
    dataset = LightGCNDataset(adj_mat, num_items, num_users)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0) # 0 workers for safety
    
    # 3. Prepare Graph
    adj_norm = build_normalized_adj(adj_mat, num_users, num_items).to(DEVICE)
    
    # 4. Prepare Masks
    # Train mask (for validation)
    train_mask = dataset.train_user_set
    
    # Val mask (for test, includes train + val items)
    val_mask = {u: set(s) for u, s in train_mask.items()}
    for entry in val_data:
        u = entry['user_idx']
        i = entry['target']
        if u not in val_mask:
            val_mask[u] = set()
        val_mask[u].add(i)
    
    # 5. Initialize Model
    model = LightGCN(num_users, num_items, EMBEDDING_DIM, N_LAYERS).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 6. Training Loop
    best_ndcg = 0.0
    best_epoch = 0
    patience = 10
    no_improve = 0
    
    # Create directory for saving model
    os.makedirs("models", exist_ok=True)
    
    epochs = 1 if args.dry_run else EPOCHS
    
    print("Start Training...")
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        total_loss = 0
        
        # tqdm for progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        steps = 0
        for user, pos, neg in pbar:
            user = user.to(DEVICE)
            pos = pos.to(DEVICE)
            neg = neg.to(DEVICE)
            
            # Forward pass: get all embeddings
            users_emb, items_emb = model(adj_norm)
            
            # Look up embeddings for current batch
            batch_users_emb = users_emb[user]
            batch_pos_emb = items_emb[pos]
            batch_neg_emb = items_emb[neg]
            
            # Calculate BPR Loss
            loss = model.bpr_loss(batch_users_emb, batch_pos_emb, batch_neg_emb)
            
            # Calculate Regularization Loss (on initial embeddings)
            user_emb_0 = model.user_embedding(user)
            pos_emb_0 = model.item_embedding(pos)
            neg_emb_0 = model.item_embedding(neg)
            
            reg_loss = model.regularization_loss(user_emb_0, pos_emb_0, neg_emb_0)
            
            # Total Loss
            final_loss = loss + LAMBDA * reg_loss
            
            optimizer.zero_grad()
            final_loss.backward()
            optimizer.step()
            
            total_loss += final_loss.item()
            pbar.set_postfix({'loss': final_loss.item()})
            
            steps += 1
            if args.dry_run and steps >= 10:
                print("Dry run: stopping after 10 batches.")
                break
            
        avg_loss = total_loss / (steps if steps > 0 else 1)
        print(f"Epoch {epoch+1} finished. Avg Loss: {avg_loss:.4f}. Time: {time.time() - start_time:.2f}s")
        
        # Validation
        if (epoch + 1) % 5 == 0 or args.dry_run:
            print("Evaluating on Validation Set...")
            metrics = evaluate(model, adj_norm, val_data, train_mask, num_items, TOP_K, dry_run=args.dry_run)
            print(f"Validation Metrics: {metrics}")
            
            current_ndcg = metrics.get('NDCG@20', 0.0)
            if current_ndcg > best_ndcg:
                best_ndcg = current_ndcg
                best_epoch = epoch + 1
                if not args.dry_run:
                    torch.save(model.state_dict(), 'models/lightgcn_model.pth')
                    print(f"New best model saved! NDCG@20: {best_ndcg:.4f}")
                no_improve = 0
            else:
                no_improve += 1
                
            if no_improve >= patience and not args.dry_run:
                print(f"Early stopping at epoch {epoch+1}")
                break
                
    # 7. Final Test
    if not args.dry_run:
        print(f"Loading best model from epoch {best_epoch} for testing...")
        if os.path.exists('models/lightgcn_model.pth'):
            model.load_state_dict(torch.load('models/lightgcn_model.pth', map_location=DEVICE))
        test_metrics = evaluate(model, adj_norm, test_data, val_mask, num_items, TOP_K)
        print(f"Test Metrics: {test_metrics}")
    else:
        print("Dry run finished.")

if __name__ == "__main__":
    main()
