import pickle
import os

data_dir = "data/processed/amazon"
history_path = os.path.join(data_dir, "user_history.pkl")

if os.path.exists(history_path):
    print(f"Loading {history_path}...")
    with open(history_path, 'rb') as f:
        data = pickle.load(f)
    print(f"Type: {type(data)}")
    print(f"Length: {len(data)}")
    if len(data) > 0:
        first_key = list(data.keys())[0]
        print(f"Sample User {first_key}: {data[first_key]}")
else:
    print("File not found.")
