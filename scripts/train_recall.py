import os
import json
import pickle
import random
import torch
import numpy as np
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import sys
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import BPRMF

# Parse command line arguments
parser = argparse.ArgumentParser(description='Train BPR-MF Recall Model')
parser.add_argument('--dataset', type=str, default='amazon',
                    choices=['amazon', 'movielens', 'frappe', 'kuairec', 'kuairec_fast'],
                    help='选择数据集 (default: amazon)')
parser.add_argument('--epochs', type=int, default=5,
                    help='训练轮数 (default: 5)')
parser.add_argument('--batch_size', type=int, default=1024,
                    help='批次大小 (default: 1024)')
parser.add_argument('--lr', type=float, default=0.001,
                    help='学习率 (default: 0.001)')
parser.add_argument('--embedding_dim', type=int, default=64,
                    help='Embedding维度 (default: 64)')
args = parser.parse_args()

# Constants
PROCESSED_DIR = f"data/processed/{args.dataset}"
BATCH_SIZE = args.batch_size
EMBEDDING_DIM = args.embedding_dim
LEARNING_RATE = args.lr
EPOCHS = args.epochs
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K = 10

def load_processed_data():
    print("Loading processed data...")
    with open(os.path.join(PROCESSED_DIR, 'train_data.pkl'), 'rb') as f:
        train_data = pickle.load(f)
    with open(os.path.join(PROCESSED_DIR, 'test_data.pkl'), 'rb') as f:
        test_data = pickle.load(f)
    with open(os.path.join(PROCESSED_DIR, 'user_map.json'), 'r') as f:
        user_map = json.load(f)
    with open(os.path.join(PROCESSED_DIR, 'item_map.json'), 'r') as f:
        item_map = json.load(f)
        
    return train_data, test_data, user_map, item_map

class BPRDataset(Dataset):
    def __init__(self, train_data, num_items, num_negatives=1):
        self.train_data = train_data
        self.num_items = num_items
        self.num_negatives = num_negatives
        
        # Precompute user positive items for fast negative sampling
        self.user_pos_items = {}
        self.all_users = []
        self.all_items = [] # Flattened list of (user, item) pairs for training
        
        print("Processing training data for BPR...")
        for entry in tqdm(train_data):
            user_idx = entry['user_idx']
            # Collect all items in sequence and target
            # Note: target is sequence shifted by 1, so we just need sequence + last element of target
            # Actually, sequence is items[:-1] and target is items[1:].
            # The union is the full set of items except the one held out for test.
            
            # Use set to get unique items
            pos_items = set(entry['sequence'])
            pos_items.update(entry['target'])
            pos_items = list(pos_items)
            
            self.user_pos_items[user_idx] = set(pos_items)
            self.all_users.append(user_idx)
            
            for item in pos_items:
                self.all_items.append((user_idx, item))
                
    def __len__(self):
        return len(self.all_items)
    
    def __getitem__(self, idx):
        user_idx, pos_item_idx = self.all_items[idx]
        
        # Negative sampling
        neg_item_idx = random.randint(0, self.num_items - 1)
        while neg_item_idx in self.user_pos_items[user_idx]:
            neg_item_idx = random.randint(0, self.num_items - 1)
            
        return torch.tensor(user_idx), torch.tensor(pos_item_idx), torch.tensor(neg_item_idx)

def evaluate(model, test_data, user_pos_items, num_items, k=10, num_negatives=100):
    model.eval()
    hits = 0
    ndcgs = 0
    
    # We evaluate on the held-out item in test_data
    # For each user, we take the target item (ground truth)
    # And sample 100 negative items that are NOT in the user's history (train + test sequence)
    
    with torch.no_grad():
        for entry in tqdm(test_data, desc="Evaluating"):
            user_idx = entry['user_idx']
            target_item = entry['target']
            
            # Combine train history and test sequence to exclude from negatives
            # entry['sequence'] in test_data should be the same as the full train sequence
            history = set(entry['sequence'])
            history.add(target_item)
            
            # Also exclude items from train set just in case
            if user_idx in user_pos_items:
                 history.update(user_pos_items[user_idx])
            
            # Sample negatives
            negatives = []
            while len(negatives) < num_negatives:
                neg = random.randint(0, num_items - 1)
                if neg not in history:
                    negatives.append(neg)
            
            # Candidates: [target_item, neg1, neg2, ...]
            candidates = [target_item] + negatives
            candidates_tensor = torch.tensor(candidates, device=DEVICE)
            user_tensor = torch.tensor([user_idx] * len(candidates), device=DEVICE)
            
            # Predict scores
            # Using predict method which calls forward
            scores = model.predict(user_tensor, candidates_tensor)
            
            # Rank
            # We want to see rank of the first item (target_item)
            # argsort descends, so we want index 0 to be high
            _, indices = torch.topk(scores, k)
            indices = indices.cpu().numpy()
            
            # Check if target (index 0) is in top K
            if 0 in indices:
                hits += 1
                # Calculate NDCG
                # rank is the position where 0 is found (0-indexed)
                rank = np.where(indices == 0)[0][0]
                ndcgs += 1.0 / np.log2(rank + 2)
                
    return hits / len(test_data), ndcgs / len(test_data)

def main():
    # Load data
    train_data, test_data, user_map, item_map = load_processed_data()
    num_users = len(user_map)
    num_items = len(item_map)
    
    print(f"Num users: {num_users}, Num items: {num_items}")
    
    # Dataset and DataLoader
    dataset = BPRDataset(train_data, num_items)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    
    # Model
    model = BPRMF(num_users, num_items, EMBEDDING_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # User positive items for evaluation exclusion
    user_pos_items = dataset.user_pos_items
    
    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for user, pos, neg in tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            user = user.to(DEVICE)
            pos = pos.to(DEVICE)
            neg = neg.to(DEVICE)
            
            optimizer.zero_grad()
            loss = model.calculate_loss(user, pos, neg)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} Loss: {total_loss / len(dataloader):.4f}")
        
        # Evaluation
        if (epoch + 1) % 1 == 0:
            hit_rate, ndcg = evaluate(model, test_data, user_pos_items, num_items, k=TOP_K)
            print(f"Eval: Hit@{TOP_K}: {hit_rate:.4f}, NDCG@{TOP_K}: {ndcg:.4f}")
            
    # Save model
    torch.save(model.state_dict(), "models/bpr_mf_model.pth")
    print("Model saved to models/bpr_mf_model.pth")

if __name__ == "__main__":
    main()
