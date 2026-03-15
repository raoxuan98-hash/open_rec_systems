"""
数据集加载器模块
支持多种推荐系统数据集的统一加载和预处理
"""

from .base_loader import BaseDatasetLoader
from .amazon_loader import AmazonDatasetLoader
from .movielens_loader import MovieLensDatasetLoader
from .frappe_loader import FrappeDatasetLoader
from .microvideo_loader import MicroVideoDatasetLoader
from .kuairec_loader import KuaiRecDatasetLoader
from .taobao_loader import TaobaoDatasetLoader

__all__ = [
    'BaseDatasetLoader',
    'AmazonDatasetLoader', 
    'MovieLensDatasetLoader',
    'FrappeDatasetLoader',
    'MicroVideoDatasetLoader',
    'KuaiRecDatasetLoader',
    'TaobaoDatasetLoader',
]
