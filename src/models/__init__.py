"""
模型模块：包含所有推荐模型
"""

from .rank_models import RankMixer, DeepFM, DIN
from .recall_models import BPRMF, LightGCN
from .advanced_rank_models import (
    FATBlock, FATBackbone, FATRanker,
    LinearCompressBlock, FactorizationMachineBlock, WukongLayer, WukongBackbone, WukongRanker,
    HybridFATWukongRanker
)

__all__ = [
    'RankMixer', 'DeepFM', 'DIN', 'BPRMF', 'LightGCN',
    'FATBlock', 'FATBackbone', 'FATRanker',
    'LinearCompressBlock', 'FactorizationMachineBlock', 'WukongLayer', 'WukongBackbone', 'WukongRanker',
    'HybridFATWukongRanker'
]
