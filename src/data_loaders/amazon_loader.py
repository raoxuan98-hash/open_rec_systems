"""
Amazon Reviews 数据集加载器（当前项目的原始数据集）
"""

import os
import json
import gzip
import pandas as pd
from typing import Dict, Tuple
from .base_loader import BaseDatasetLoader


class AmazonDatasetLoader(BaseDatasetLoader):
    """
    Amazon Reviews 数据集加载器
    支持 Electronics, Books, Movies 等多个品类
    """
    
    DATASET_NAME = "amazon"
    DOWNLOAD_URLS = {
        "electronics": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Electronics_5.json.gz",
        "books": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Books_5.json.gz",
        "movies": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Movies_and_TV_5.json.gz",
    }
    
    def __init__(self, category: str = "electronics", **kwargs):
        """
        Args:
            category: 商品品类，可选 electronics, books, movies
        """
        super().__init__(**kwargs)
        self.category = category
        self.data_dir = os.path.join(self.data_dir, f"amazon_{category}")
        os.makedirs(self.data_dir, exist_ok=True)
    
    def download(self) -> bool:
        """下载Amazon数据集"""
        import urllib.request
        
        json_file = os.path.join(self.data_dir, f"reviews_{self.category}_5.json")
        gz_file = json_file + ".gz"
        
        if os.path.exists(json_file):
            print(f"[{self.DATASET_NAME}] Data already exists at {json_file}")
            return True
        
        url = self.DOWNLOAD_URLS.get(self.category)
        if not url:
            print(f"[{self.DATASET_NAME}] Unknown category: {self.category}")
            return False
        
        print(f"[{self.DATASET_NAME}] Downloading from {url}...")
        try:
            urllib.request.urlretrieve(url, gz_file)
            print(f"[{self.DATASET_NAME}] Download completed, extracting...")
            
            # 解压
            with gzip.open(gz_file, 'rb') as f_in:
                with open(json_file, 'wb') as f_out:
                    f_out.write(f_in.read())
            
            os.remove(gz_file)
            print(f"[{self.DATASET_NAME}] Extraction completed")
            return True
            
        except Exception as e:
            print(f"[{self.DATASET_NAME}] Download failed: {e}")
            return False
    
    def load_raw_data(self) -> pd.DataFrame:
        """加载原始JSON数据"""
        json_file = os.path.join(self.data_dir, f"reviews_{self.category}_5.json")
        
        if not os.path.exists(json_file):
            print(f"[{self.DATASET_NAME}] File not found: {json_file}")
            return None
        
        print(f"[{self.DATASET_NAME}] Loading from {json_file}...")
        
        data = []
        with open(json_file, 'r') as f:
            for line in f:
                data.append(json.loads(line))
        
        df = pd.DataFrame(data)
        print(f"[{self.DATASET_NAME}] Loaded {len(df)} reviews")
        return df
    
    def process_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        处理Amazon数据
        字段: reviewerID, asin, unixReviewTime, overall
        """
        print(f"[{self.DATASET_NAME}] Processing data...")
        
        # 选择需要的列
        df = df[['reviewerID', 'asin', 'unixReviewTime', 'overall']].copy()
        
        # 重命名列
        df = df.rename(columns={
            'reviewerID': 'user_id',
            'asin': 'item_id',
            'unixReviewTime': 'timestamp',
            'overall': 'rating'
        })
        
        # 创建ID映射
        user_map = {u: i for i, u in enumerate(df['user_id'].unique())}
        item_map = {i: j for j, i in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_map)
        df['item_idx'] = df['item_id'].map(item_map)
        
        print(f"[{self.DATASET_NAME}] Users: {len(user_map)}, Items: {len(item_map)}")
        return df, user_map, item_map
