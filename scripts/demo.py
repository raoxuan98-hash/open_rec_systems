import os
import json
import pickle
import torch
import numpy as np
import heapq
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import BPRMF, RankMixer

# Constants
PROCESSED_DIR = "data/processed"
EMBEDDING_DIM = 64
MAX_SEQ_LEN = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data():
    print("Loading data maps...")
    with open(os.path.join(PROCESSED_DIR, 'user_map.json'), 'r') as f:
        user_map = json.load(f)
    with open(os.path.join(PROCESSED_DIR, 'item_map.json'), 'r') as f:
        item_map = json.load(f)
    
    # Invert maps for display
    inv_user_map = {v: k for k, v in user_map.items()}
    inv_item_map = {v: k for k, v in item_map.items()}
    
    print("Loading test data for user history...")
    with open(os.path.join(PROCESSED_DIR, 'test_data.pkl'), 'rb') as f:
        test_data = pickle.load(f)
        
    return user_map, item_map, inv_user_map, inv_item_map, test_data

def get_user_history(user_idx, test_data):
    # Find user in test_data
    # In a real system, this would be a database lookup
    for entry in test_data:
        if entry['user_idx'] == user_idx:
            return entry['sequence'], entry['sequence_times']
    return [], []

def main():
    # 1. Load Data
    user_map, item_map, inv_user_map, inv_item_map, test_data = load_data()
    num_users = len(user_map)
    num_items = len(item_map)
    
    print(f"Total Users: {num_users}, Total Items: {num_items}")
    
    # 2. Load Models
    print("Loading models...")
    
    # Recall Model
    recall_model = BPRMF(num_users, num_items, EMBEDDING_DIM).to(DEVICE)
    recall_model.load_state_dict(torch.load("models/bpr_mf_model.pth", map_location=DEVICE))
    recall_model.eval()
    
    # Rank Model
    rank_model = RankMixer(num_users, num_items, EMBEDDING_DIM, max_seq_len=MAX_SEQ_LEN).to(DEVICE)
    rank_model.load_state_dict(torch.load("models/rank_mixer_model.pth", map_location=DEVICE))
    rank_model.eval()
    
    # 3. Select a Sample User
    # Pick a random user from test_data
    sample_entry = test_data[0] # Just pick the first one
    user_idx = sample_entry['user_idx']
    user_id = inv_user_map[user_idx]
    
    print(f"\nDemonstrating recommendation for User ID: {user_id} (Index: {user_idx})")
    
    # Get History
    history_items, history_times = get_user_history(user_idx, test_data)
    print(f"User History Length: {len(history_items)}")
    print(f"Last 5 interacted items: {[inv_item_map.get(i, str(i)) for i in history_items[-5:]]}")
    
    # 4. Recall Stage
    print("\n--- Stage 1: Recall (Candidate Generation) ---")
    with torch.no_grad():
        user_tensor = torch.tensor([user_idx], device=DEVICE)
        # Get scores for all items
        recall_scores = recall_model.predict(user_tensor).cpu().numpy().flatten()
        
        # Filter out history items
        history_set = set(history_items)
        # Set scores of history items to -inf
        for item in history_items:
            recall_scores[item] = -np.inf
            
        # Get Top-50 candidates
        # argsort is ascending, so take last 50 and reverse
        candidate_indices = np.argsort(recall_scores)[-50:][::-1].copy()
        
        print(f"Generated {len(candidate_indices)} candidates using BPRMF.")
        print(f"Top 3 Recall Candidates: {[inv_item_map.get(i, str(i)) for i in candidate_indices[:3]]}")

    # 5. Ranking Stage
    print("\n--- Stage 2: Ranking (RankMixer) ---")
    
    # Prepare inputs for RankMixer
    # We need to rank all 50 candidates
    batch_size = len(candidate_indices)
    
    # User indices repeated
    rank_user_indices = torch.tensor([user_idx] * batch_size, dtype=torch.long, device=DEVICE)
    
    # Item indices (candidates)
    rank_item_indices = torch.tensor(candidate_indices, dtype=torch.long, device=DEVICE)
    
    # History
    # Truncate to MAX_SEQ_LEN
    curr_hist_items = history_items[-MAX_SEQ_LEN:]
    curr_hist_times = history_times[-MAX_SEQ_LEN:]
    
    # Pad history
    # Padding value is num_items (as per our training change)
    padding_value = num_items
    pad_len = MAX_SEQ_LEN - len(curr_hist_items)
    
    if pad_len > 0:
        # Pad at the beginning or end? 
        # pad_sequence pads at the end. In train_rank.py we used pad_sequence with batch_first=True.
        # But we also used truncation [-MAX_SEQ_LEN:].
        # If history is shorter than MAX_SEQ_LEN, we pad.
        # pad_sequence pads at the end.
        
        # IMPORTANT: In train_rank.py, we used pad_sequence which pads at the END.
        # But for transformer with positional embedding, alignment matters.
        # Usually we pad at the end.
        
        padded_hist_items = curr_hist_items + [padding_value] * pad_len
        padded_hist_times = curr_hist_times + [0] * pad_len # Time padding with 0
    else:
        padded_hist_items = curr_hist_items
        padded_hist_times = curr_hist_times
        
    # Replicate history for all candidates
    rank_hist_indices = torch.tensor([padded_hist_items] * batch_size, dtype=torch.long, device=DEVICE)
    rank_hist_times = torch.tensor([padded_hist_times] * batch_size, dtype=torch.long, device=DEVICE)
    
    # Create mask (True for padding)
    rank_hist_mask = (rank_hist_indices == padding_value)
    
    # Target Times
    # Assume target time is shortly after the last interaction
    if len(history_times) > 0:
        last_time = history_times[-1]
        target_time = last_time + 100 # Arbitrary small delta
    else:
        target_time = 0
        
    rank_target_times = torch.tensor([target_time] * batch_size, dtype=torch.long, device=DEVICE)
    
    # Run RankMixer
    with torch.no_grad():
        ctr_logits, rating_preds = rank_model(
            rank_user_indices,
            rank_item_indices,
            rank_hist_indices,
            rank_hist_times,
            rank_target_times,
            rank_hist_mask
        )
        
        # Apply Sigmoid to get probabilities
        ctr_probs = torch.sigmoid(ctr_logits).cpu().numpy().flatten()
        predicted_ratings = rating_preds.cpu().numpy().flatten()
        
    # 6. Final Selection
    # Combine results
    final_results = []
    for i in range(batch_size):
        item_idx = candidate_indices[i]
        score = ctr_probs[i]
        rating = predicted_ratings[i]
        final_results.append((item_idx, score, rating))
        
    # Sort by CTR score descending
    final_results.sort(key=lambda x: x[1], reverse=True)
    
    print("\n--- Final Top 5 Recommendations ---")
    print(f"{'Item ID':<15} | {'CTR Score':<10} | {'Pred Rating':<10}")
    print("-" * 45)
    
    for item_idx, score, rating in final_results[:5]:
        item_id = inv_item_map.get(item_idx, "Unknown")
        print(f"{item_id:<15} | {score:.4f}     | {rating:.2f}")

if __name__ == "__main__":
    main()
