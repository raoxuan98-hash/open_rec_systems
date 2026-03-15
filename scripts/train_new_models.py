import os
import json
import pickle
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import argparse
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

# Import models
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import DeepFM, DIN

# Constants
PROCESSED_DIR = "data/processed"
BATCH_SIZE = 512
EMBEDDING_DIM = 64
LEARNING_RATE = 0.001
EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SEQ_LEN = 50
NUM_NEGATIVES = 1 
RATING_LOSS_WEIGHT = 0.5

def load_processed_data():
    print("Loading processed data...")
    # Try multiple paths
    data_dir = PROCESSED_DIR
    if not os.path.exists(data_dir):
        data_dir = "data/processed/amazon" # Fallback for some envs
    
    with open(os.path.join(data_dir, 'train_data.pkl'), 'rb') as f:
        train_data = pickle.load(f)
    with open(os.path.join(data_dir, 'test_data.pkl'), 'rb') as f:
        test_data = pickle.load(f)
    with open(os.path.join(data_dir, 'user_map.json'), 'r') as f:
        user_map = json.load(f)
    with open(os.path.join(data_dir, 'item_map.json'), 'r') as f:
        item_map = json.load(f)
        
    return train_data, test_data, user_map, item_map

class RankDataset(Dataset):
    def __init__(self, data_list, num_items, is_training=True):
        self.data_list = data_list
        self.num_items = num_items
        self.is_training = is_training
        self.indices = [] 
        
        print(f"Indexing {'training' if is_training else 'test'} data...")
        
        for data_idx, entry in enumerate(tqdm(data_list)):
            if is_training:
                targets = entry['target']
                for i in range(len(targets)):
                    self.indices.append((data_idx, i, -1))
                    for _ in range(NUM_NEGATIVES):
                        neg_item = random.randint(0, num_items - 1)
                        self.indices.append((data_idx, i, neg_item))
            else:
                self.indices.append((data_idx, -1, -1))
                neg_item = random.randint(0, num_items - 1)
                self.indices.append((data_idx, -1, neg_item))

    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        data_idx, target_idx, neg_item = self.indices[idx]
        entry = self.data_list[data_idx]
        user_idx = entry['user_idx']
        
        seq_items = entry['sequence']
        seq_times = entry['sequence_times']
        
        if self.is_training:
            curr_history_items = seq_items[:target_idx+1]
            curr_history_times = seq_times[:target_idx+1]
            
            targets = entry['target']
            target_times_list = entry['target_times']
            target_ratings_list = entry['target_ratings']
            
            actual_target_item = targets[target_idx]
            actual_target_time = target_times_list[target_idx]
            actual_target_rating = target_ratings_list[target_idx]
            
        else:
            curr_history_items = seq_items
            curr_history_times = seq_times
            
            actual_target_item = entry['target']
            actual_target_time = entry['target_time']
            actual_target_rating = entry['target_rating']
            
        if neg_item != -1:
            target_item = neg_item
            target_time = actual_target_time
            label_ctr = 0.0
            label_rating = 0.0
        else:
            target_item = actual_target_item
            target_time = actual_target_time
            label_ctr = 1.0
            label_rating = float(actual_target_rating)
            
        return {
            'user': user_idx,
            'hist_items': curr_history_items,
            'hist_times': curr_history_times,
            'target_item': target_item,
            'target_time': target_time,
            'label_ctr': label_ctr,
            'label_rating': label_rating
        }

def get_collate_fn(num_items):
    def collate_fn(batch):
        return collate_fn_inner(batch, padding_value=num_items)
    return collate_fn

def collate_fn_inner(batch, padding_value=0):
    user_indices = []
    item_indices = []
    target_times = []
    labels_ctr = []
    labels_rating = []
    
    hist_items_list = []
    hist_times_list = []
    
    for sample in batch:
        user_indices.append(sample['user'])
        item_indices.append(sample['target_item'])
        target_times.append(sample['target_time'])
        labels_ctr.append(sample['label_ctr'])
        labels_rating.append(sample['label_rating'])
        
        hist_items = sample['hist_items'][-MAX_SEQ_LEN:]
        hist_times = sample['hist_times'][-MAX_SEQ_LEN:]
        
        hist_items_list.append(torch.tensor(hist_items, dtype=torch.long))
        hist_times_list.append(torch.tensor(hist_times, dtype=torch.long))
        
    hist_items_pad = pad_sequence(hist_items_list, batch_first=True, padding_value=padding_value)
    hist_times_pad = pad_sequence(hist_times_list, batch_first=True, padding_value=0)
    
    mask = (hist_items_pad == padding_value)
    
    return {
        'user_indices': torch.tensor(user_indices, dtype=torch.long),
        'item_indices': torch.tensor(item_indices, dtype=torch.long),
        'target_times': torch.tensor(target_times, dtype=torch.long),
        'history_indices': hist_items_pad,
        'history_times': hist_times_pad,
        'history_mask': mask,
        'label_ctr': torch.tensor(labels_ctr, dtype=torch.float),
        'label_rating': torch.tensor(labels_rating, dtype=torch.float)
    }

def train(model, dataloader, optimizer, criterion_ctr, criterion_rating, dry_run=False):
    model.train()
    total_loss = 0
    total_ctr_loss = 0
    total_rating_loss = 0
    
    steps = 0
    for batch in tqdm(dataloader, desc="Training"):
        user_indices = batch['user_indices'].to(DEVICE)
        item_indices = batch['item_indices'].to(DEVICE)
        target_times = batch['target_times'].to(DEVICE)
        history_indices = batch['history_indices'].to(DEVICE)
        history_times = batch['history_times'].to(DEVICE)
        history_mask = batch['history_mask'].to(DEVICE)
        label_ctr = batch['label_ctr'].to(DEVICE).unsqueeze(1)
        label_rating = batch['label_rating'].to(DEVICE).unsqueeze(1)
        
        optimizer.zero_grad()
        
        pred_ctr, pred_rating = model(
            user_indices, 
            item_indices, 
            history_indices, 
            history_times, 
            target_times, 
            history_mask
        )
        
        loss_ctr = criterion_ctr(pred_ctr, label_ctr)
        
        pos_mask = (label_ctr == 1.0)
        if pos_mask.sum() > 0:
            loss_rating = criterion_rating(pred_rating[pos_mask], label_rating[pos_mask])
        else:
            loss_rating = torch.tensor(0.0, device=DEVICE)
            
        loss = loss_ctr + RATING_LOSS_WEIGHT * loss_rating
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_ctr_loss += loss_ctr.item()
        total_rating_loss += loss_rating.item()
        
        steps += 1
        if dry_run and steps >= 10:
            print("Dry run: stopping after 10 batches.")
            break
        
    return total_loss / steps, total_ctr_loss / steps, total_rating_loss / steps

def evaluate(model, dataloader, criterion_ctr, criterion_rating, dry_run=False):
    model.eval()
    all_labels_ctr = []
    all_preds_ctr = []
    all_labels_rating = []
    all_preds_rating = []
    
    steps = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            user_indices = batch['user_indices'].to(DEVICE)
            item_indices = batch['item_indices'].to(DEVICE)
            target_times = batch['target_times'].to(DEVICE)
            history_indices = batch['history_indices'].to(DEVICE)
            history_times = batch['history_times'].to(DEVICE)
            history_mask = batch['history_mask'].to(DEVICE)
            label_ctr = batch['label_ctr'].to(DEVICE).unsqueeze(1)
            label_rating = batch['label_rating'].to(DEVICE).unsqueeze(1)
            
            pred_ctr, pred_rating = model(
                user_indices, 
                item_indices, 
                history_indices, 
                history_times, 
                target_times, 
                history_mask
            )
            
            all_labels_ctr.extend(label_ctr.cpu().numpy().flatten())
            all_preds_ctr.extend(torch.sigmoid(pred_ctr).cpu().numpy().flatten())
            
            pos_mask = (label_ctr == 1.0).flatten()
            if pos_mask.sum() > 0:
                all_labels_rating.extend(label_rating[pos_mask].cpu().numpy().flatten())
                all_preds_rating.extend(pred_rating[pos_mask].cpu().numpy().flatten())
            
            steps += 1
            if dry_run and steps >= 5:
                break

    if len(all_labels_ctr) > 0:
        try:
            auc = roc_auc_score(all_labels_ctr, all_preds_ctr)
        except ValueError:
            auc = 0.5 
    else:
        auc = 0.5
    
    if len(all_labels_rating) > 0:
        mse = mean_squared_error(all_labels_rating, all_preds_rating)
        rmse = np.sqrt(mse)
    else:
        rmse = 0.0
        
    return auc, rmse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, choices=['deepfm', 'din'], help='Model to train')
    parser.add_argument('--dry-run', action='store_true', help='Run simple test with few batches')
    args = parser.parse_args()
    
    print(f"Device: {DEVICE}")
    print(f"Model: {args.model}")
    print(f"Dry Run: {args.dry_run}")
    
    train_data, test_data, user_map, item_map = load_processed_data()
    num_users = len(user_map)
    num_items = len(item_map)
    
    print(f"Num users: {num_users}, Num items: {num_items}")
    
    train_dataset = RankDataset(train_data, num_items, is_training=True)
    test_dataset = RankDataset(test_data, num_items, is_training=False)
    
    collate_fn = get_collate_fn(num_items)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)
    
    if args.model == 'deepfm':
        model = DeepFM(num_users, num_items, EMBEDDING_DIM).to(DEVICE)
    elif args.model == 'din':
        model = DIN(num_users, num_items, EMBEDDING_DIM).to(DEVICE)
        
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    criterion_ctr = nn.BCEWithLogitsLoss()
    criterion_rating = nn.MSELoss()
    
    epochs = 1 if args.dry_run else EPOCHS
    
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        loss, loss_ctr, loss_rating = train(model, train_loader, optimizer, criterion_ctr, criterion_rating, dry_run=args.dry_run)
        print(f"Train Loss: {loss:.4f} (CTR: {loss_ctr:.4f}, Rating: {loss_rating:.4f})")
        
        auc, rmse = evaluate(model, test_loader, criterion_ctr, criterion_rating, dry_run=args.dry_run)
        print(f"Test AUC: {auc:.4f}, Rating RMSE: {rmse:.4f}")
        
    if not args.dry_run:
        save_path = f"pytorch_reco/{args.model}_model.pth"
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")
    else:
        print("Dry run completed. Model not saved.")

if __name__ == "__main__":
    main()
