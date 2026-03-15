import os
import json
import pickle
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import sys
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import RankMixer, FATRanker
from sklearn.metrics import roc_auc_score, mean_squared_error

# Parse command line arguments
parser = argparse.ArgumentParser(description='Train Rank Model')
parser.add_argument('--dataset', type=str, default='amazon',
                    choices=['amazon', 'movielens', 'frappe', 'kuairec', 'kuairec_fast'],
                    help='选择数据集 (default: amazon)')
parser.add_argument('--model', type=str, default='rankmixer',
                    choices=['rankmixer', 'fat'],
                    help='选择模型 (default: rankmixer)')
parser.add_argument('--epochs', type=int, default=5,
                    help='训练轮数 (default: 5)')
parser.add_argument('--batch_size', type=int, default=512,
                    help='批次大小 (default: 512)')
parser.add_argument('--lr', type=float, default=0.001,
                    help='学习率 (default: 0.001)')
parser.add_argument('--embedding_dim', type=int, default=64,
                    help='Embedding维度 (default: 64)')
parser.add_argument('--max_seq_len', type=int, default=50,
                    help='最大序列长度 (default: 50)')
parser.add_argument('--num_negatives', type=int, default=1,
                    help='每个正样本的负样本数 (default: 1)')
parser.add_argument('--rating_loss_weight', type=float, default=0.5,
                    help='评分损失权重 (default: 0.5)')
parser.add_argument('--num_heads', type=int, default=8,
                    help='FAT模型head数量 (default: 8)')
parser.add_argument('--num_basis', type=int, default=8,
                    help='FAT模型basis数量 (default: 8)')
parser.add_argument('--num_blocks', type=int, default=2,
                    help='FAT模型block层数 (default: 2)')
args = parser.parse_args()

# Constants
PROCESSED_DIR = f"data/processed/{args.dataset}"
BATCH_SIZE = args.batch_size
EMBEDDING_DIM = args.embedding_dim
LEARNING_RATE = args.lr
EPOCHS = args.epochs
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SEQ_LEN = args.max_seq_len
NUM_NEGATIVES = args.num_negatives
RATING_LOSS_WEIGHT = args.rating_loss_weight
MODEL_TYPE = args.model
NUM_HEADS = args.num_heads
NUM_BASIS = args.num_basis
NUM_BLOCKS = args.num_blocks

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

class RankDataset(Dataset):
    def __init__(self, data_list, num_items, is_training=True):
        self.data_list = data_list
        self.num_items = num_items
        self.is_training = is_training
        self.indices = []
        
        print(f"Indexing {'training' if is_training else 'test'} data for RankMixer...")
        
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

def train(model, dataloader, optimizer, criterion_ctr, criterion_rating, model_type='rankmixer'):
    model.train()
    total_loss = 0
    total_ctr_loss = 0
    total_rating_loss = 0
    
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
        
        if model_type == 'rankmixer':
            pred_ctr, pred_rating = model(
                user_indices, 
                item_indices, 
                history_indices, 
                history_times, 
                target_times, 
                history_mask
            )
        elif model_type == 'fat':
            # FATRanker returns logits for CTR prediction
            pred_ctr_logits, _ = model(
                user_indices, 
                item_indices, 
                history_indices, 
                history_times, 
                target_times, 
                history_mask
            )
            pred_ctr = pred_ctr_logits
            # For FAT model, we don't predict rating directly, use CTR prediction as placeholder
            pred_rating = pred_ctr_logits
        
        loss_ctr = criterion_ctr(pred_ctr, label_ctr)
        
        pos_mask = (label_ctr == 1.0)
        if pos_mask.sum() > 0 and model_type == 'rankmixer':
            loss_rating = criterion_rating(pred_rating[pos_mask], label_rating[pos_mask])
        else:
            loss_rating = torch.tensor(0.0, device=DEVICE)
            
        loss = loss_ctr + RATING_LOSS_WEIGHT * loss_rating
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_ctr_loss += loss_ctr.item()
        total_rating_loss += loss_rating.item()
        
    return total_loss / len(dataloader), total_ctr_loss / len(dataloader), total_rating_loss / len(dataloader)

def evaluate(model, dataloader, criterion_ctr, criterion_rating, model_type='rankmixer'):
    model.eval()
    all_labels_ctr = []
    all_preds_ctr = []
    all_labels_rating = []
    all_preds_rating = []
    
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
            
            if model_type == 'rankmixer':
                pred_ctr, pred_rating = model(
                    user_indices, 
                    item_indices, 
                    history_indices, 
                    history_times, 
                    target_times, 
                    history_mask
                )
            elif model_type == 'fat':
                pred_ctr_logits, _ = model(
                    user_indices, 
                    item_indices, 
                    history_indices, 
                    history_times, 
                    target_times, 
                    history_mask
                )
                pred_ctr = pred_ctr_logits
                pred_rating = pred_ctr_logits
            
            all_labels_ctr.extend(label_ctr.cpu().numpy().flatten())
            all_preds_ctr.extend(torch.sigmoid(pred_ctr).cpu().numpy().flatten())
            
            pos_mask = (label_ctr == 1.0).flatten()
            if pos_mask.sum() > 0 and model_type == 'rankmixer':
                all_labels_rating.extend(label_rating[pos_mask].cpu().numpy().flatten())
                all_preds_rating.extend(pred_rating[pos_mask].cpu().numpy().flatten())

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
        mse = 0.0
        rmse = 0.0
        
    return auc, mse, rmse

def main():
    train_data, test_data, user_map, item_map = load_processed_data()
    num_users = len(user_map)
    num_items = len(item_map)
    
    print(f"Num users: {num_users}, Num items: {num_items}")
    
    train_dataset = RankDataset(train_data, num_items, is_training=True)
    test_dataset = RankDataset(test_data, num_items, is_training=False)
    
    collate_fn = get_collate_fn(num_items)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)
    
    # 创建模型
    if MODEL_TYPE == 'rankmixer':
        model = RankMixer(num_users, num_items, EMBEDDING_DIM, max_seq_len=MAX_SEQ_LEN).to(DEVICE)
        model_name = "rank_mixer"
    elif MODEL_TYPE == 'fat':
        model = FATRanker(
            num_users=num_users, 
            num_items=num_items, 
            embedding_dim=EMBEDDING_DIM, 
            num_heads=NUM_HEADS,
            num_basis=NUM_BASIS,
            num_blocks=NUM_BLOCKS,
            max_seq_len=MAX_SEQ_LEN
        ).to(DEVICE)
        model_name = f"fat_{NUM_HEADS}h_{NUM_BASIS}b_{NUM_BLOCKS}l"
    
    print(f"Using model: {MODEL_TYPE.upper()}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    criterion_ctr = nn.BCEWithLogitsLoss()
    criterion_rating = nn.MSELoss()
    
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")
        loss, loss_ctr, loss_rating = train(model, train_loader, optimizer, criterion_ctr, criterion_rating, model_type=MODEL_TYPE)
        print(f"Train Loss: {loss:.4f} (CTR: {loss_ctr:.4f}, Rating: {loss_rating:.4f})")
        
        auc, mse, rmse = evaluate(model, test_loader, criterion_ctr, criterion_rating, model_type=MODEL_TYPE)
        print(f"Test AUC: {auc:.4f}, Rating RMSE: {rmse:.4f}")
        
    save_path = f"models/{args.dataset}_{model_name}_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    main()
