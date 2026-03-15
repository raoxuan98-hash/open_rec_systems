import os
import requests
import gzip
import shutil

DATA_URL = "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Electronics_5.json.gz"
DATA_DIR = "pytorch_reco/data"
FILE_NAME = "reviews_Electronics_5.json.gz"
JSON_FILE_NAME = "reviews_Electronics_5.json"

def download_file(url, dest_folder, file_name):
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
    
    file_path = os.path.join(dest_folder, file_name)
    
    if os.path.exists(file_path):
        print(f"{file_name} already exists. Skipping download.")
        return file_path
        
    print(f"Downloading {url}...")
    try:
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024):
                    f.write(chunk)
            print(f"Downloaded {file_name} to {dest_folder}")
        else:
            print(f"Failed to download. Status code: {response.status_code}")
            return None
    except Exception as e:
        print(f"Error downloading: {e}")
        return None
    return file_path

def extract_gzip(file_path, dest_folder, output_name):
    output_path = os.path.join(dest_folder, output_name)
    if os.path.exists(output_path):
        print(f"{output_name} already exists. Skipping extraction.")
        return output_path

    print(f"Extracting {file_path}...")
    try:
        with gzip.open(file_path, 'rb') as f_in:
            with open(output_path, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        print(f"Extracted to {output_path}")
    except Exception as e:
        print(f"Error extracting: {e}")
        return None
    return output_path

if __name__ == "__main__":
    gz_path = download_file(DATA_URL, DATA_DIR, FILE_NAME)
    if gz_path:
        extract_gzip(gz_path, DATA_DIR, JSON_FILE_NAME)
