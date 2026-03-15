"""
MovieLens 数据集加载器
支持 ml-latest-small, ml-32m, ml-20m 等版本
"""

import os
import pandas as pd
from typing import Dict, Tuple
from .base_loader import BaseDatasetLoader


class MovieLensDatasetLoader(BaseDatasetLoader):
    """MovieLens 数据集加载器"""
    
    DATASET_NAME = "movielens"
    DOWNLOAD_URLS = {
        "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "ml-32m": "https://files.grouplens.org/datasets/movielens/ml-32m.zip",
        "ml-20m": "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
        "ml-latest": "https://files.grouplens.org/datasets/movielens/ml-latest.zip",
    }
    
    def __init__(self, version: str = "ml-latest-small", **kwargs):
        """
        Args:
            version: MovieLens版本，可选 ml-latest-small, ml-32m, ml-20m, ml-latest
        """
        super().__init__(**kwargs)
        self.version = version
        self.data_dir = os.path.join(self.data_dir, version)
        os.makedirs(self.data_dir, exist_ok=True)
    
    def download(self) -> bool:
        """下载并解压MovieLens数据集"""
        import urllib.request
        import zipfile
        
        # 检查是否已存在
        ratings_file = os.path.join(self.data_dir, "ratings.csv")
        if os.path.exists(ratings_file):
            print(f"[{self.DATASET_NAME}] Data already exists at {ratings_file}")
            return True
        
        url = self.DOWNLOAD_URLS.get(self.version)
        if not url:
            print(f"[{self.DATASET_NAME}] Unknown version: {self.version}")
            return False
        
        zip_path = os.path.join(self.data_dir, f"{self.version}.zip")
        
        # 下载
        print(f"[{self.DATASET_NAME}] Downloading from {url}...")
        try:
            urllib.request.urlretrieve(url, zip_path)
            print(f"[{self.DATASET_NAME}] Download completed")
            
            # 解压
            print(f"[{self.DATASET_NAME}] Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            
            # 移动文件到正确位置
            extracted_dir = os.path.join(self.data_dir, self.version)
            if os.path.exists(extracted_dir):
                for file in os.listdir(extracted_dir):
                    src = os.path.join(extracted_dir, file)
                    dst = os.path.join(self.data_dir, file)
                    if not os.path.exists(dst):
                        os.rename(src, dst)
                os.rmdir(extracted_dir)
            
            # 删除zip文件
            os.remove(zip_path)
            print(f"[{self.DATASET_NAME}] Extraction completed")
            return True
            
        except Exception as e:
            print(f"[{self.DATASET_NAME}] Download failed: {e}")
            return False
    
    def load_raw_data(self) -> pd.DataFrame:
        """加载原始评分数据"""
        ratings_file = os.path.join(self.data_dir, "ratings.csv")
        
        if not os.path.exists(ratings_file):
            print(f"[{self.DATASET_NAME}] Ratings file not found: {ratings_file}")
            return None
        
        print(f"[{self.DATASET_NAME}] Loading ratings from {ratings_file}...")
        df = pd.read_csv(ratings_file)
        
        print(f"[{self.DATASET_NAME}] Loaded {len(df)} ratings")
        return df
    
    def process_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        处理MovieLens数据
        字段映射: userId -> user_idx, movieId -> item_idx, timestamp -> timestamp, rating -> rating
        """
        print(f"[{self.DATASET_NAME}] Processing data...")
        
        # 重命名列以统一格式
        df = df.rename(columns={
            'userId': 'user_id',
            'movieId': 'item_id',
            'timestamp': 'timestamp'
        })
        
        # 创建ID映射
        user_map = {u: i for i, u in enumerate(df['user_id'].unique())}
        item_map = {i: j for j, i in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_map)
        df['item_idx'] = df['item_id'].map(item_map)
        
        print(f"[{self.DATASET_NAME}] Users: {len(user_map)}, Items: {len(item_map)}")
        
        return df, user_map, item_map
