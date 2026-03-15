import pickle
import os

data_dir = "data/processed/amazon"
train_path = os.path.join(data_dir, "train_data.pkl")

if os.path.exists(train_path):
    print(f"Loading {train_path}...")
    with open(train_path, 'rb') as f:
        data = pickle.load(f)
    print(f"Type: {type(data)}")
    print(f"Length: {len(data)}")
    if len(data) > 0:
        print(f"Sample: {data[0]}")
else:
    print("File not found.")
