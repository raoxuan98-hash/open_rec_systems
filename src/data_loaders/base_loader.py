"""
数据集加载器的基类，定义通用接口
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
import scipy.sparse as sp
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Union


class BaseDatasetLoader(ABC):
    """所有数据集加载器的基类"""
    
    # 子类必须定义这些属性
    DATASET_NAME = ""  # 数据集名称
    DOWNLOAD_URLS = {}  # 下载链接字典
    
    def __init__(self, data_dir: str = "data", processed_dir: str = "data/processed"):
        """
        Args:
            data_dir: 原始数据存放目录
            processed_dir: 处理后数据存放目录
        """
        self.data_dir = data_dir
        self.processed_dir = processed_dir
        self.raw_file_path = None
        
        # 确保目录存在
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(processed_dir, exist_ok=True)
        
    @abstractmethod
    def download(self) -> bool:
        """
        下载数据集
        Returns:
            bool: 是否下载成功
        """
        pass
    
    @abstractmethod
    def load_raw_data(self) -> pd.DataFrame:
        """
        加载原始数据
        Returns:
            DataFrame: 原始数据
        """
        pass
    
    @abstractmethod
    def process_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        处理原始数据，统一字段格式
        Args:
            df: 原始DataFrame
        Returns:
            (processed_df, user_map, item_map)
        """
        pass
    
    def create_sequences_and_splits(self, df: pd.DataFrame) -> Tuple[List, List, List, Dict, Dict, sp.spmatrix]:
        """
        创建序列并划分训练/验证/测试集（通用实现）
        假设df已包含user_idx, item_idx, timestamp字段
        
        Split Strategy: Leave-One-Out
        - Train: items[:-2]
        - Validation: items[-2]
        - Test: items[-1]
        """
        print(f"[{self.DATASET_NAME}] Creating sequences and splits...")
        
        # 按用户和时间排序
        df = df.sort_values(['user_idx', 'timestamp'])
        
        train_data = []
        val_data = []
        test_data = []
        user_history = {}
        
        # For adjacency matrix
        train_row = []
        train_col = []
        
        # 按用户分组
        user_groups = df.groupby('user_idx')
        
        for user_idx, group in user_groups:
            items = group['item_idx'].tolist()
            times = group['timestamp'].tolist()
            
            # 获取评分或标签（如果有）
            if 'rating' in group.columns:
                ratings = group['rating'].tolist()
            elif 'label' in group.columns:
                ratings = group['label'].tolist()
            else:
                ratings = [1.0] * len(items)  # 默认评分为1
            
            if len(items) < 3:
                continue
            
            # 保存用户完整历史
            user_history[user_idx] = {
                'items': items,
                'times': times,
                'ratings': ratings
            }
            
            # Train split
            train_items = items[:-2]
            train_times = times[:-2]
            train_ratings = ratings[:-2]
            
            train_data.append({
                'user_idx': user_idx,
                'sequence': train_items,
                'sequence_times': train_times,
                'sequence_ratings': train_ratings,
                'target': items[1:-2],  # 预测下一个物品 (excluding val)
                'target_times': times[1:-2],
                'target_ratings': ratings[1:-2]
            })
            
            # Add to adjacency matrix (only train items)
            for item in train_items:
                train_row.append(user_idx)
                train_col.append(item)
            
            # Validation split: items[-2]
            val_data.append({
                'user_idx': user_idx,
                'sequence': items[:-2],
                'sequence_times': times[:-2],
                'sequence_ratings': ratings[:-2],
                'target': items[-2],
                'target_time': times[-2],
                'target_rating': ratings[-2]
            })
            
            # Test split: items[-1]
            test_data.append({
                'user_idx': user_idx,
                'sequence': items[:-1],
                'sequence_times': times[:-1],
                'sequence_ratings': ratings[:-1],
                'target': items[-1],
                'target_time': times[-1],
                'target_rating': ratings[-1]
            })
        
        # 简单的物品特征（流行度）
        item_counts = df['item_idx'].value_counts().to_dict()
        item_features = {int(idx): {'popularity': int(count)} for idx, count in item_counts.items()}
        
        # Create sparse adjacency matrix
        num_users = len(df['user_idx'].unique())
        num_items = len(df['item_idx'].unique())
        # Use max index to determine shape safely, in case some users/items are filtered out
        # But user_map/item_map are usually built on full df.
        # Let's rely on df unique counts or max idx.
        max_user_idx = df['user_idx'].max()
        max_item_idx = df['item_idx'].max()
        
        # Shape should be (max_idx + 1) to cover all indices
        adj_mat = sp.coo_matrix((np.ones(len(train_row)), (train_row, train_col)), 
                                shape=(max_user_idx + 1, max_item_idx + 1))
        
        return train_data, val_data, test_data, user_history, item_features, adj_mat
    
    def save_processed(self, train: List, val: List, test: List, user_history: Dict, 
                       item_features: Dict, adj_mat: sp.spmatrix, user_map: Dict, item_map: Dict):
        """保存处理后的数据"""
        output_dir = os.path.join(self.processed_dir, self.DATASET_NAME)
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"[{self.DATASET_NAME}] Saving processed data to {output_dir}...")
        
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
        # 转换numpy/pandas类型为Python原生类型
        # 智能处理key类型：如果是数字则转int，否则保持str
        def convert_key(k):
            if isinstance(k, (int, np.integer)):
                return int(k)
            elif isinstance(k, str):
                return k
            else:
                return str(k)
        
        def convert_val(v):
            if isinstance(v, (int, np.integer)):
                return int(v)
            else:
                return v
        
        user_map_clean = {convert_key(k): convert_val(v) for k, v in user_map.items()}
        item_map_clean = {convert_key(k): convert_val(v) for k, v in item_map.items()}
        
        with open(os.path.join(output_dir, 'user_map.json'), 'w') as f:
            json.dump(user_map_clean, f)
        with open(os.path.join(output_dir, 'item_map.json'), 'w') as f:
            json.dump(item_map_clean, f)
        
        print(f"[{self.DATASET_NAME}] Done! Stats:")
        print(f"  - Users: {len(user_map)}, Items: {len(item_map)}")
        print(f"  - Train samples: {len(train)}")
        print(f"  - Val samples: {len(val)}")
        print(f"  - Test samples: {len(test)}")
    
    def run_full_pipeline(self):
        """执行完整的数据处理流程"""
        print(f"\n{'='*60}")
        print(f"Processing {self.DATASET_NAME} Dataset")
        print(f"{'='*60}")
        
        # 1. 下载数据
        if not self.download():
            print(f"[{self.DATASET_NAME}] Download failed or skipped")
            return False
        
        # 2. 加载原始数据
        df = self.load_raw_data()
        if df is None:
            return False
        
        # 3. 处理数据
        df, user_map, item_map = self.process_data(df)
        
        # 4. 创建序列和划分
        train, val, test, user_history, item_features, adj_mat = self.create_sequences_and_splits(df)
        
        # 5. 保存
        self.save_processed(train, val, test, user_history, item_features, adj_mat, user_map, item_map)
        
        return True
