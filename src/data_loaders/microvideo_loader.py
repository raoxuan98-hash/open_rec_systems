"""
MicroVideo-1.7M 微视频推荐数据集加载器
"""

import os
import pandas as pd
from typing import Dict, Tuple
from .base_loader import BaseDatasetLoader


class MicroVideoDatasetLoader(BaseDatasetLoader):
    """
    MicroVideo-1.7M 数据集加载器
    
    特点：
    - 170万微视频
    - 包含512维视觉特征（封面图Inception-v3提取）
    - 适合多模态推荐研究
    """
    
    DATASET_NAME = "microvideo"
    DOWNLOAD_URLS = {
        "github": "https://github.com/whn09/THACIL",
    }
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_dir = os.path.join(self.data_dir, self.DATASET_NAME)
        os.makedirs(self.data_dir, exist_ok=True)
    
    def download(self) -> bool:
        """
        MicroVideo数据集需要从GitHub手动下载
        访问: https://github.com/whn09/THACIL
        """
        csv_file = os.path.join(self.data_dir, "train_data.csv")
        
        if os.path.exists(csv_file):
            print(f"[{self.DATASET_NAME}] Data already exists at {csv_file}")
            return True
        
        print(f"[{self.DATASET_NAME}] Please download MicroVideo-1.7M dataset manually:")
        print(f"  1. Visit: {self.DOWNLOAD_URLS['github']}")
        print(f"  2. Follow instructions to download train_data.csv and image features")
        print(f"  3. Save to: {self.data_dir}")
        
        return False
    
    def load_raw_data(self) -> pd.DataFrame:
        """加载MicroVideo数据"""
        csv_file = os.path.join(self.data_dir, "train_data.csv")
        
        if not os.path.exists(csv_file):
            print(f"[{self.DATASET_NAME}] File not found: {csv_file}")
            return None
        
        print(f"[{self.DATASET_NAME}] Loading from {csv_file}...")
        df = pd.read_csv(csv_file)
        print(f"[{self.DATASET_NAME}] Loaded {len(df)} interactions")
        
        return df
    
    def process_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        处理MicroVideo数据
        字段: user_id, video_id, click, timestamp, category
        """
        print(f"[{self.DATASET_NAME}] Processing data...")
        
        # 确定列名
        user_col = 'user_id' if 'user_id' in df.columns else 'user'
        item_col = 'video_id' if 'video_id' in df.columns else 'video'
        label_col = 'click' if 'click' in df.columns else 'label'
        
        # 重命名列
        df = df.rename(columns={
            user_col: 'user_id',
            item_col: 'item_id',
            label_col: 'rating',
        })
        
        # 处理时间戳
        if 'timestamp' not in df.columns:
            print(f"[{self.DATASET_NAME}] No timestamp found, using index")
            df['timestamp'] = range(len(df))
        
        # 创建ID映射
        user_map = {u: i for i, u in enumerate(df['user_id'].unique())}
        item_map = {i: j for j, i in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_map)
        df['item_idx'] = df['item_id'].map(item_map)
        
        # 保存类别信息（如果有）
        if 'category' in df.columns:
            print(f"[{self.DATASET_NAME}] Category info available")
        
        print(f"[{self.DATASET_NAME}] Users: {len(user_map)}, Items: {len(item_map)}")
        return df, user_map, item_map
    
    def load_image_features(self) -> pd.DataFrame:
        """
        加载视频封面图像特征（512维）
        返回: numpy array of shape (num_items, 512)
        """
        import numpy as np
        
        feature_file = os.path.join(self.data_dir, "train_cover_image_feature.npy")
        
        if not os.path.exists(feature_file):
            print(f"[{self.DATASET_NAME}] Image features not found: {feature_file}")
            return None
        
        print(f"[{self.DATASET_NAME}] Loading image features from {feature_file}...")
        features = np.load(feature_file)
        print(f"[{self.DATASET_NAME}] Image features shape: {features.shape}")
        
        return features
