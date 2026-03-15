"""
Frappe 上下文感知推荐数据集加载器
"""

import os
import pandas as pd
from typing import Dict, Tuple
from .base_loader import BaseDatasetLoader


class FrappeDatasetLoader(BaseDatasetLoader):
    """
    Frappe 数据集加载器
    
    包含上下文特征：daytime, weekday, isweekend, homework, cost, weather, country, city
    适用于上下文感知推荐 (Context-Aware Recommendation)
    """
    
    DATASET_NAME = "frappe"
    DOWNLOAD_URLS = {
        "huggingface": "https://huggingface.co/datasets/reczoo/Frappe_x1",
        "github": "https://github.com/reczoo/Datasets",
    }
    
    def __init__(self, source: str = "huggingface", **kwargs):
        """
        Args:
            source: 数据来源，可选 "huggingface" 或手动下载
        """
        super().__init__(**kwargs)
        self.source = source
        self.data_dir = os.path.join(self.data_dir, self.DATASET_NAME)
        os.makedirs(self.data_dir, exist_ok=True)
    
    def download(self) -> bool:
        """
        Frappe数据集需要从HuggingFace或GitHub手动下载
        或者使用 datasets 库加载
        """
        frappe_csv = os.path.join(self.data_dir, "frappe.csv")
        
        if os.path.exists(frappe_csv):
            print(f"[{self.DATASET_NAME}] Data already exists at {frappe_csv}")
            return True
        
        print(f"[{self.DATASET_NAME}] Please download Frappe dataset manually:")
        print(f"  1. Visit: {self.DOWNLOAD_URLS['huggingface']}")
        print(f"  2. Or use: pip install datasets && python -c \"from datasets import load_dataset; ds=load_dataset('reczoo/Frappe_x1'); ds.save_to_disk('{self.data_dir}')\"")
        print(f"  3. Save frappe.csv to: {self.data_dir}")
        
        # 尝试使用 datasets 库自动下载
        try:
            from datasets import load_dataset
            print(f"[{self.DATASET_NAME}] Trying to download using datasets library...")
            dataset = load_dataset("reczoo/Frappe_x1")
            
            # 合并训练集和测试集以获取完整数据
            train_df = dataset['train'].to_pandas()
            test_df = dataset['test'].to_pandas()
            full_df = pd.concat([train_df, test_df], ignore_index=True)
            
            full_df.to_csv(frappe_csv, index=False)
            print(f"[{self.DATASET_NAME}] Downloaded and saved to {frappe_csv}")
            return True
            
        except ImportError:
            print(f"[{self.DATASET_NAME}] 'datasets' library not installed. Please install: pip install datasets")
            return False
        except Exception as e:
            print(f"[{self.DATASET_NAME}] Auto-download failed: {e}")
            return False
    
    def load_raw_data(self) -> pd.DataFrame:
        """加载Frappe数据"""
        frappe_csv = os.path.join(self.data_dir, "frappe.csv")
        
        if not os.path.exists(frappe_csv):
            print(f"[{self.DATASET_NAME}] File not found: {frappe_csv}")
            return None
        
        print(f"[{self.DATASET_NAME}] Loading from {frappe_csv}...")
        df = pd.read_csv(frappe_csv)
        print(f"[{self.DATASET_NAME}] Loaded {len(df)} records with columns: {df.columns.tolist()}")
        
        return df
    
    def process_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        处理Frappe数据
        字段: user, item, daytime, weekday, isweekend, homework, cost, weather, country, city, label
        """
        print(f"[{self.DATASET_NAME}] Processing data...")
        
        # 确定用户和物品字段名
        user_col = 'user' if 'user' in df.columns else 'user_id'
        item_col = 'item' if 'item' in df.columns else 'item_id'
        
        # 重命名列
        df = df.rename(columns={
            user_col: 'user_id',
            item_col: 'item_id',
            'label': 'rating'  # 将label作为评分
        })
        
        # Frappe没有时间戳，使用索引作为伪时间戳
        if 'timestamp' not in df.columns:
            print(f"[{self.DATASET_NAME}] No timestamp found, using row index as pseudo-timestamp")
            df = df.reset_index()
            df['timestamp'] = df['index']
        
        # 创建ID映射
        user_map = {u: i for i, u in enumerate(df['user_id'].unique())}
        item_map = {i: j for j, i in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_map)
        df['item_idx'] = df['item_id'].map(item_map)
        
        # 保存上下文特征（可选）
        context_cols = ['daytime', 'weekday', 'isweekend', 'homework', 'cost', 'weather', 'country', 'city']
        available_context = [c for c in context_cols if c in df.columns]
        if available_context:
            print(f"[{self.DATASET_NAME}] Context features available: {available_context}")
        
        print(f"[{self.DATASET_NAME}] Users: {len(user_map)}, Items: {len(item_map)}")
        return df, user_map, item_map
