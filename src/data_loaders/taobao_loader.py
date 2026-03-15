"""
TaobaoAds 淘宝展示广告数据集加载器
"""

import os
import pandas as pd
from typing import Dict, Tuple
from .base_loader import BaseDatasetLoader


class TaobaoDatasetLoader(BaseDatasetLoader):
    """
    Taobao 展示广告点击率预估数据集加载器
    
    特点：
    - 114万用户，2600万广告展示记录
    - 包含用户画像特征（性别、年龄、消费档次等）
    - 包含商品特征（类目、品牌、价格等）
    - 包含用户行为日志（浏览、加购、收藏、购买）
    """
    
    DATASET_NAME = "taobao"
    DOWNLOAD_URLS = {
        "tianchi": "https://tianchi.aliyun.com/dataset/56",
        "zenodo": "https://zenodo.org/records/8088629",
    }
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_dir = os.path.join(self.data_dir, self.DATASET_NAME)
        os.makedirs(self.data_dir, exist_ok=True)
    
    def download(self) -> bool:
        """
        Taobao数据集需要从阿里云天池或Zenodo手动下载
        """
        raw_sample = os.path.join(self.data_dir, "raw_sample.csv")
        
        if os.path.exists(raw_sample) or os.path.exists(raw_sample + ".tar"):
            print(f"[{self.DATASET_NAME}] Data already exists")
            return True
        
        print(f"[{self.DATASET_NAME}] Please download Taobao dataset manually:")
        print(f"  Option 1 - Tianchi: {self.DOWNLOAD_URLS['tianchi']}")
        print(f"  Option 2 - Zenodo: {self.DOWNLOAD_URLS['zenodo']}")
        print(f"  Required files: raw_sample.csv, ad_feature.csv, user_profile.csv")
        print(f"  Save to: {self.data_dir}")
        
        return False
    
    def _extract_tar_if_needed(self, filepath: str) -> str:
        """如果文件是tar格式，解压它"""
        import tarfile
        
        if filepath.endswith('.tar') and os.path.exists(filepath):
            extract_path = filepath[:-4]  # 去掉.tar
            if not os.path.exists(extract_path):
                print(f"[{self.DATASET_NAME}] Extracting {filepath}...")
                with tarfile.open(filepath, 'r') as tar:
                    tar.extractall(os.path.dirname(filepath))
            return extract_path
        return filepath
    
    def load_raw_data(self) -> pd.DataFrame:
        """
        加载Taobao交互数据
        合并 raw_sample + ad_feature + user_profile
        """
        raw_sample_path = os.path.join(self.data_dir, "raw_sample.csv")
        raw_sample_tar = raw_sample_path + ".tar"
        
        # 尝试找到文件
        if os.path.exists(raw_sample_tar):
            raw_sample_path = self._extract_tar_if_needed(raw_sample_tar)
        
        if not os.path.exists(raw_sample_path):
            print(f"[{self.DATASET_NAME}] File not found: {raw_sample_path}")
            return None
        
        print(f"[{self.DATASET_NAME}] Loading raw_sample from {raw_sample_path}...")
        df = pd.read_csv(raw_sample_path)
        print(f"[{self.DATASET_NAME}] Loaded {len(df)} samples")
        
        # 尝试加载广告特征
        ad_feature_path = os.path.join(self.data_dir, "ad_feature.csv")
        ad_feature_tar = ad_feature_path + ".tar"
        if os.path.exists(ad_feature_tar):
            ad_feature_path = self._extract_tar_if_needed(ad_feature_tar)
        
        if os.path.exists(ad_feature_path):
            print(f"[{self.DATASET_NAME}] Loading ad features...")
            ad_df = pd.read_csv(ad_feature_path)
            df = df.merge(ad_df, on='adgroup_id', how='left')
        
        # 尝试加载用户特征
        user_profile_path = os.path.join(self.data_dir, "user_profile.csv")
        user_profile_tar = user_profile_path + ".tar"
        if os.path.exists(user_profile_tar):
            user_profile_path = self._extract_tar_if_needed(user_profile_tar)
        
        if os.path.exists(user_profile_path):
            print(f"[{self.DATASET_NAME}] Loading user profiles...")
            user_df = pd.read_csv(user_profile_path)
            df = df.merge(user_df, left_on='user_id', right_on='userid', how='left')
        
        print(f"[{self.DATASET_NAME}] Final columns: {df.columns.tolist()}")
        return df
    
    def process_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        处理Taobao数据
        核心字段: user_id, adgroup_id, time_stamp, clk (click)
        """
        print(f"[{self.DATASET_NAME}] Processing data...")
        
        # 重命名列
        df = df.rename(columns={
            'user_id': 'user_id',
            'adgroup_id': 'item_id',
            'time_stamp': 'timestamp',
            'clk': 'rating',  # 点击作为评分 (0或1)
        })
        
        # 确保rating是数值
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
        
        # 创建ID映射
        user_map = {u: i for i, u in enumerate(df['user_id'].unique())}
        item_map = {i: j for j, i in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_map)
        df['item_idx'] = df['item_id'].map(item_map)
        
        # 保存用户特征（如果有）
        user_feature_cols = ['cms_segid', 'cms_group_id', 'final_gender_code', 
                            'age_level', 'pvalue_level', 'shopping_level', 
                            'occupation', 'new_user_class_level']
        available_user_feats = [c for c in user_feature_cols if c in df.columns]
        if available_user_feats:
            print(f"[{self.DATASET_NAME}] User features available: {available_user_feats}")
        
        # 保存物品特征（如果有）
        item_feature_cols = ['cate_id', 'campaign_id', 'customer_id', 'brand', 'price']
        available_item_feats = [c for c in item_feature_cols if c in df.columns]
        if available_item_feats:
            print(f"[{self.DATASET_NAME}] Item features available: {available_item_feats}")
        
        print(f"[{self.DATASET_NAME}] Users: {len(user_map)}, Items: {len(item_map)}")
        return df, user_map, item_map
