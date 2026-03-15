import os
import pickle
import json
import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

DATA_DIR = "data/processed/amazon"

def main():
    print(f"Loading user history from {DATA_DIR}...")
    
    with open(os.path.join(DATA_DIR, 'user_history.pkl'), 'rb') as f:
        user_history = pickle.load(f)
        
    with open(os.path.join(DATA_DIR, 'user_map.json'), 'r') as f:
        user_map = json.load(f)
        
    with open(os.path.join(DATA_DIR, 'item_map.json'), 'r') as f:
        item_map = json.load(f)
        
    num_users = len(user_map)
    num_items = len(item_map)
    
    print(f"Users: {num_users}, Items: {num_items}")
    
    train_data = []
    val_data = []
    test_data = []
    
    train_row = []
    train_col = []
    
    print("Processing splits...")
    for user_idx, history in tqdm(user_history.items()):
        items = history['items']
        times = history['times']
        ratings = history['ratings']
        
        # Ensure user_idx is int
        user_idx = int(user_idx)
        
        if len(items) < 3:
            continue
            
        # Leave-One-Out Split
        # Train: items[:-2]
        # Val: items[-2]
        # Test: items[-1]
        
        # Train
        train_items = items[:-2]
        train_times = times[:-2]
        train_ratings = ratings[:-2]
        
        train_data.append({
            'user_idx': user_idx,
            'sequence': train_items,
            'sequence_times': train_times,
            'sequence_ratings': train_ratings,
            'target': items[1:-2], # Next item prediction within train set
            'target_times': times[1:-2],
            'target_ratings': ratings[1:-2]
        })
        
        # Add to adjacency matrix (only train items)
        for item in train_items:
            train_row.append(user_idx)
            train_col.append(item)
            
        # Val
        val_data.append({
            'user_idx': user_idx,
            'sequence': items[:-2],
            'sequence_times': times[:-2],
            'sequence_ratings': ratings[:-2],
            'target': items[-2],
            'target_time': times[-2],
            'target_rating': ratings[-2]
        })
        
        # Test
        test_data.append({
            'user_idx': user_idx,
            'sequence': items[:-1],
            'sequence_times': times[:-1],
            'sequence_ratings': ratings[:-1],
            'target': items[-1],
            'target_time': times[-1],
            'target_rating': ratings[-1]
        })
        
    print("Creating adjacency matrix...")
    adj_mat = sp.coo_matrix((np.ones(len(train_row)), (train_row, train_col)), shape=(num_users, num_items))
    
    print(f"Saving to {DATA_DIR}...")
    
    with open(os.path.join(DATA_DIR, 'train_data.pkl'), 'wb') as f:
        pickle.dump(train_data, f)
        
    with open(os.path.join(DATA_DIR, 'val_data.pkl'), 'wb') as f:
        pickle.dump(val_data, f)
        
    with open(os.path.join(DATA_DIR, 'test_data.pkl'), 'wb') as f:
        pickle.dump(test_data, f)
        
    sp.save_npz(os.path.join(DATA_DIR, 'adj_mat.npz'), adj_mat)
    
    print("Done.")

if __name__ == "__main__":
    main()
