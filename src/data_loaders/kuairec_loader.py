"""
KuaiRec 快手视频推荐数据集加载器
"""

import os
import pandas as pd
from typing import Dict, Tuple
from .base_loader import BaseDatasetLoader


class KuaiRecDatasetLoader(BaseDatasetLoader):
    """
    KuaiRec 数据集加载器
    
    特点：
    - 首个稠密度高达99.6%的全曝光推荐数据集
    - 包含大矩阵和小矩阵两个子集
    - 包含用户社交关系、视频类别等丰富特征
    """
    
    DATASET_NAME = "kuairec"
    DOWNLOAD_URLS = {
        "main": "https://zenodo.org/records/18164998/files/KuaiRec.zip",
    }
    
    def __init__(self, matrix_type: str = "big", **kwargs):
        """
        Args:
            matrix_type: 矩阵类型，可选 "big" (大矩阵, 16.3%稠密度) 或 "small" (小矩阵, 99.6%稠密度)
        """
        super().__init__(**kwargs)
        self.matrix_type = matrix_type
        self.data_dir = os.path.join(self.data_dir, self.DATASET_NAME)
        os.makedirs(self.data_dir, exist_ok=True)
    
    def download(self) -> bool:
        """下载KuaiRec数据集"""
        import urllib.request
        import zipfile
        
        csv_file = os.path.join(self.data_dir, f"{self.matrix_type}_matrix.csv")
        if os.path.exists(csv_file):
            print(f"[{self.DATASET_NAME}] Data already exists at {csv_file}")
            return True
        
        url = self.DOWNLOAD_URLS["main"]
        zip_path = os.path.join(self.data_dir, "KuaiRec.zip")
        
        print(f"[{self.DATASET_NAME}] Downloading from {url}...")
        print(f"[{self.DATASET_NAME}] Note: File size is about 500MB, may take a while...")
        
        try:
            urllib.request.urlretrieve(url, zip_path)
            print(f"[{self.DATASET_NAME}] Download completed, extracting...")
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            
            os.remove(zip_path)
            print(f"[{self.DATASET_NAME}] Extraction completed")
            return True
            
        except Exception as e:
            print(f"[{self.DATASET_NAME}] Download failed: {e}")
            print(f"[{self.DATASET_NAME}] Please download manually from: {url}")
            return False
    
    def load_raw_data(self) -> pd.DataFrame:
        """加载KuaiRec交互数据"""
        csv_file = os.path.join(self.data_dir, "data", f"{self.matrix_type}_matrix.csv")
        
        # 尝试不同路径（处理版本差异）
        if not os.path.exists(csv_file):
            # 检查是否有子目录（如 KuaiRec 2.0）
            subdirs = [d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))]
            for subdir in subdirs:
                potential_path = os.path.join(self.data_dir, subdir, "data", f"{self.matrix_type}_matrix.csv")
                if os.path.exists(potential_path):
                    csv_file = potential_path
                    break
        
        if not os.path.exists(csv_file):
            csv_file = os.path.join(self.data_dir, f"{self.matrix_type}_matrix.csv")
        
        if not os.path.exists(csv_file):
            print(f"[{self.DATASET_NAME}] File not found: {csv_file}")
            return None
        
        print(f"[{self.DATASET_NAME}] Loading from {csv_file}...")
        df = pd.read_csv(csv_file)
        print(f"[{self.DATASET_NAME}] Loaded {len(df)} interactions")
        print(f"[{self.DATASET_NAME}] Columns: {df.columns.tolist()}")
        
        return df
    
    def process_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        处理KuaiRec数据
        核心字段: user_id, video_id, play_duration, video_duration, watch_ratio, timestamp
        """
        print(f"[{self.DATASET_NAME}] Processing data...")
        
        # 重命名列（保持一致性）
        column_mapping = {
            'user_id': 'user_id',
            'video_id': 'item_id',
        }
        
        # 处理时间戳字段
        if 'timestamp' in df.columns:
            column_mapping['timestamp'] = 'timestamp'
        elif 'time' in df.columns:
            column_mapping['time'] = 'timestamp'
        else:
            # 如果没有时间戳，创建伪时间戳
            print(f"[{self.DATASET_NAME}] No timestamp found, creating pseudo-timestamp")
            df['timestamp'] = range(len(df))
        
        # watch_ratio作为评分（观看比例）
        if 'watch_ratio' in df.columns:
            df['rating'] = df['watch_ratio']
        elif 'play_duration' in df.columns and 'video_duration' in df.columns:
            df['rating'] = df['play_duration'] / df['video_duration'].clip(lower=1)
        else:
            df['rating'] = 1.0
        
        df = df.rename(columns=column_mapping)
        
        # 过滤有效的交互（watch_ratio > 0 表示观看了视频）
        if 'watch_ratio' in df.columns:
            df = df[df['watch_ratio'] > 0].copy()
        
        # 创建ID映射
        user_map = {u: i for i, u in enumerate(df['user_id'].unique())}
        item_map = {i: j for j, i in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_map)
        df['item_idx'] = df['item_id'].map(item_map)
        
        print(f"[{self.DATASET_NAME}] Users: {len(user_map)}, Items: {len(item_map)}")
        print(f"[{self.DATASET_NAME}] Valid interactions: {len(df)}")
        
        return df, user_map, item_map
