import os
import json
import pickle
import pandas as pd
import numpy as np
import scipy.sparse as sp

DATA_DIR = "data"
JSON_FILE_NAME = "reviews_Electronics_5.json"
PROCESSED_DIR = "data/processed"

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    data = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                data.append(json.loads(line))
    except FileNotFoundError:
        print(f"File {file_path} not found. Please run download_data.py first.")
        return None
    return pd.DataFrame(data)

def process_data(df):
    print("Processing data...")
    # Filter columns
    # We keep 'reviewerID', 'asin', 'unixReviewTime'
    # 'overall' is rating, we can keep it if needed
    df = df[['reviewerID', 'asin', 'unixReviewTime', 'overall']]
    
    # Encode IDs
    user_map = {u: i for i, u in enumerate(df['reviewerID'].unique())}
    item_map = {i: j for j, i in enumerate(df['asin'].unique())}
    
    df['user_idx'] = df['reviewerID'].map(user_map)
    df['item_idx'] = df['asin'].map(item_map)
    
    # Sort by user and time
    df = df.sort_values(['user_idx', 'unixReviewTime'])
    
    return df, user_map, item_map

def create_sequences_and_splits(df):
    print("Creating sequences and splits...")
    
    # Group by user to get history
    # Sort is already done
    user_groups = df.groupby('user_idx')
    
    train_data = []
    val_data = []
    test_data = []
    user_history = {}
    item_features = {} # Placeholder for item features (e.g. popularity)
    
    # Calculate item popularity for simple feature
    item_counts = df['item_idx'].value_counts().to_dict()
    for item_idx, count in item_counts.items():
        item_features[item_idx] = {'popularity': count}

    # For adjacency matrix
    train_row = []
    train_col = []

    for user_idx, group in user_groups:
        items = group['item_idx'].tolist()
        times = group['unixReviewTime'].tolist()
        ratings = group['overall'].tolist()
        
        # Filter users with < 3 items
        if len(items) < 3:
            continue
            
        # Standard Leave-One-Out Split
        # Train: items[:-2]
        # Val: items[-2] (Validation is 2nd last)
        # Test: items[-1] (Test is last)
        
        # We store the full sequence for the user in history
        user_history[user_idx] = {
            'items': items,
            'times': times,
            'ratings': ratings
        }
        
        # Train split
        # Input: items[:-2] (excluding val and test)
        # Target: items[1:-1] (next item in the training sequence)
        train_items = items[:-2]
        train_times = times[:-2]
        train_ratings = ratings[:-2]
        
        train_data.append({
            'user_idx': user_idx,
            'sequence': train_items,
            'sequence_times': train_times,
            'sequence_ratings': train_ratings,
            'target': items[1:-2], # Next item prediction within train set (excluding val item)
            'target_times': times[1:-2],
            'target_ratings': ratings[1:-2]
        })
        
        # Add to adjacency matrix (only train items)
        for item in train_items:
            train_row.append(user_idx)
            train_col.append(item)
        
        # Validation split
        # Input: items[:-2] (same as train sequence)
        # Target: items[-2] (the validation item)
        val_data.append({
            'user_idx': user_idx,
            'sequence': items[:-2],
            'sequence_times': times[:-2],
            'sequence_ratings': ratings[:-2],
            'target': items[-2],
            'target_time': times[-2],
            'target_rating': ratings[-2]
        })
        
        # Test split
        # Input: items[:-1] (train + val)
        # Target: items[-1] (the test item)
        test_data.append({
            'user_idx': user_idx,
            'sequence': items[:-1],
            'sequence_times': times[:-1],
            'sequence_ratings': ratings[:-1],
            'target': items[-1],
            'target_time': times[-1],
            'target_rating': ratings[-1]
        })
        
    # Create sparse adjacency matrix
    num_users = len(df['user_idx'].unique())
    num_items = len(df['item_idx'].unique())
    adj_mat = sp.coo_matrix((np.ones(len(train_row)), (train_row, train_col)), shape=(num_users, num_items))
        
    return train_data, val_data, test_data, user_history, item_features, adj_mat

def save_processed(train, val, test, user_history, item_features, adj_mat, user_map, item_map, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Saving processed data to {output_dir}...")
    
    # Save as pickle for easy loading
    with open(os.path.join(output_dir, 'train_data.pkl'), 'wb') as f:
        pickle.dump(train, f)
        
    with open(os.path.join(output_dir, 'val_data.pkl'), 'wb') as f:
        pickle.dump(val, f)

    with open(os.path.join(output_dir, 'test_data.pkl'), 'wb') as f:
        pickle.dump(test, f)
        
    with open(os.path.join(output_dir, 'user_history.pkl'), 'wb') as f:
        pickle.dump(user_history, f)
        
    with open(os.path.join(output_dir, 'item_features.pkl'), 'wb') as f:
        pickle.dump(item_features, f)
        
    sp.save_npz(os.path.join(output_dir, 'adj_mat.npz'), adj_mat)
        
    with open(os.path.join(output_dir, 'user_map.json'), 'w') as f:
        json.dump(user_map, f)
        
    with open(os.path.join(output_dir, 'item_map.json'), 'w') as f:
        json.dump(item_map, f)
        
    print("Done.")

if __name__ == "__main__":
    file_path = os.path.join(DATA_DIR, JSON_FILE_NAME)
    if not os.path.exists(file_path):
        # Check if gz exists
        gz_path = file_path + ".gz"
        if not os.path.exists(gz_path):
             print(f"Data file not found at {file_path} or {gz_path}. Please run download_data.py.")
             exit(1)
        else:
             print(f"Found {gz_path}, but not extracted. Please run download_data.py to extract.")
             # Or just extract here? The download script handles extraction.
             # We assume download_data.py is run.
             exit(1)
             
    df = load_data(file_path)
    if df is not None:
        df, user_map, item_map = process_data(df)
        train, val, test, user_history, item_features, adj_mat = create_sequences_and_splits(df)
        
        print(f"Total users: {len(user_map)}")
        print(f"Total items: {len(item_map)}")
        print(f"Train samples: {len(train)}")
        print(f"Val samples: {len(val)}")
        print(f"Test samples: {len(test)}")
        
        save_processed(train, val, test, user_history, item_features, adj_mat, user_map, item_map, PROCESSED_DIR)
