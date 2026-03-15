"""
FAT和Wukong高级排序模型使用示例

本示例展示了如何使用从TensorFlow代码抽取并转换为PyTorch的FAT和Wukong模块
"""

import torch
import torch.nn as nn
from src.models import FATRanker, WukongRanker, HybridFATWukongRanker, FATBlock, WukongLayer


def demo_fat_block():
    """FAT Block使用示例"""
    print("=" * 60)
    print("FAT Block (Field-Aware Transformer Block) 演示")
    print("=" * 60)
    
    # 参数设置
    batch_size = 4
    token_num = 16  # 特征域数量（如用户历史行为序列长度）
    d_model = 64    # 嵌入维度
    num_heads = 8   # Attention head数量
    num_basis = 8   # Basis矩阵数量
    
    # 创建输入
    x = torch.randn(batch_size, token_num, d_model)
    print(f"输入形状: {x.shape} [batch_size, token_num, d_model]")
    
    # 创建FAT Block
    fat_block = FATBlock(
        d_model=d_model,
        num_heads=num_heads,
        num_basis=num_basis,
        meta_emb_dim=16,
        ffn_ratio=2,
        dropout=0.1
    )
    
    # 前向传播
    output, attn_weights = fat_block(x)
    
    print(f"输出形状: {output.shape}")
    print(f"Attention权重形状: {attn_weights.shape} [batch, heads, token, token]")
    print()
    print("FAT Block核心组件:")
    print("  1. Token Bias: 每个特征域有可学习的偏置向量")
    print("  2. Hypernetwork: 动态生成field-specific投影矩阵")
    print("  3. Basis矩阵: 共享的basis矩阵通过系数组合")
    print("  4. Field-Pair Modulation: 可学习的field pair权重")
    print()


def demo_wukong_layer():
    """Wukong Layer使用示例"""
    print("=" * 60)
    print("Wukong Layer 演示")
    print("=" * 60)
    
    # 参数设置
    batch_size = 4
    num_emb_in = 16     # 输入特征域数量
    dim_emb = 64        # 嵌入维度
    num_emb_lcb = 8     # LCB输出特征域数量
    num_emb_fmb = 8     # FMB输出特征域数量
    rank_fmb = 12       # FMB低秩矩阵的秩
    dim_hidden = 256    # FMB内部MLP隐藏层维度
    
    # 创建输入
    x = torch.randn(batch_size, num_emb_in, dim_emb)
    print(f"输入形状: {x.shape} [batch_size, num_emb, dim_emb]")
    
    # 创建Wukong Layer
    wukong_layer = WukongLayer(
        dim_emb=dim_emb,
        num_emb_in=num_emb_in,
        num_emb_lcb=num_emb_lcb,
        num_emb_fmb=num_emb_fmb,
        rank_fmb=rank_fmb,
        dim_hidden=dim_hidden,
        dropout=0.1
    )
    
    # 前向传播
    output = wukong_layer(x)
    
    print(f"输出形状: {output.shape}")
    print()
    print("Wukong Layer核心组件:")
    print("  1. LCB (Linear Compress Block): 线性压缩特征域数量")
    print("  2. FMB (Factorization Machine Block): 因子分解机特征交互")
    print("  3. 残差连接和RMS Norm")
    print()


def demo_fat_ranker():
    """FAT Ranker使用示例"""
    print("=" * 60)
    print("FAT Ranker (排序模型) 演示")
    print("=" * 60)
    
    # 参数设置
    num_users = 1000
    num_items = 5000
    embedding_dim = 64
    batch_size = 4
    seq_len = 20  # 用户历史序列长度
    
    # 创建模型
    model = FATRanker(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim,
        num_heads=8,
        num_basis=8,
        num_blocks=2,
        max_seq_len=50,
        dropout=0.1
    )
    
    print(f"模型参数:")
    print(f"  用户数: {num_users}, 物品数: {num_items}")
    print(f"  嵌入维度: {embedding_dim}")
    print(f"  FAT Blocks: 2层, 8 heads, 8 basis")
    
    # 创建模拟输入
    user_indices = torch.randint(0, num_users, (batch_size,))
    item_indices = torch.randint(0, num_items, (batch_size,))
    history_indices = torch.randint(0, num_items, (batch_size, seq_len))
    history_times = torch.randint(0, 1000, (batch_size, seq_len))
    target_times = torch.randint(1000, 2000, (batch_size,))
    
    # 前向传播
    logits, _ = model(user_indices, item_indices, history_indices, 
                      history_times, target_times)
    
    print(f"输入:")
    print(f"  用户索引: {user_indices.shape}")
    print(f"  目标物品: {item_indices.shape}")
    print(f"  历史序列: {history_indices.shape}")
    print(f"输出: {logits.shape} (CTR预测分数)")
    print()


def demo_wukong_ranker():
    """Wukong Ranker使用示例"""
    print("=" * 60)
    print("Wukong Ranker (排序模型) 演示")
    print("=" * 60)
    
    # 参数设置
    num_users = 1000
    num_items = 5000
    embedding_dim = 64
    batch_size = 4
    seq_len = 20
    
    # 创建模型
    model = WukongRanker(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim,
        num_layers=4,
        num_emb_lcb=16,
        num_emb_fmb=16,
        rank_fmb=24,
        dim_hidden=1024,
        max_seq_len=50,
        dropout=0.1
    )
    
    print(f"模型参数:")
    print(f"  用户数: {num_users}, 物品数: {num_items}")
    print(f"  嵌入维度: {embedding_dim}")
    print(f"  Wukong Layers: 4层")
    print(f"  LCB输出: 16, FMB输出: 16, Rank: 24")
    
    # 创建模拟输入
    user_indices = torch.randint(0, num_users, (batch_size,))
    item_indices = torch.randint(0, num_items, (batch_size,))
    history_indices = torch.randint(0, num_items, (batch_size, seq_len))
    history_times = torch.randint(0, 1000, (batch_size, seq_len))
    target_times = torch.randint(1000, 2000, (batch_size,))
    
    # 前向传播
    logits, _ = model(user_indices, item_indices, history_indices,
                      history_times, target_times)
    
    print(f"输入:")
    print(f"  用户索引: {user_indices.shape}")
    print(f"  目标物品: {item_indices.shape}")
    print(f"  历史序列: {history_indices.shape}")
    print(f"输出: {logits.shape} (CTR预测分数)")
    print()


def demo_hybrid_ranker():
    """Hybrid FAT+Wukong Ranker使用示例"""
    print("=" * 60)
    print("Hybrid FAT+Wukong Ranker (混合排序模型) 演示")
    print("=" * 60)
    
    # 参数设置
    num_users = 1000
    num_items = 5000
    embedding_dim = 64
    batch_size = 4
    seq_len = 20
    
    # 创建模型
    model = HybridFATWukongRanker(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim,
        fat_num_blocks=2,
        fat_num_heads=8,
        fat_num_basis=8,
        wukong_num_layers=2,
        wukong_num_emb_lcb=8,
        wukong_num_emb_fmb=8,
        wukong_rank_fmb=16,
        wukong_dim_hidden=512,
        max_seq_len=50,
        dropout=0.1
    )
    
    print(f"模型参数:")
    print(f"  用户数: {num_users}, 物品数: {num_items}")
    print(f"  嵌入维度: {embedding_dim}")
    print(f"  FAT Backbone: 2层, 8 heads, 8 basis")
    print(f"  Wukong Backbone: 2层")
    print(f"  特点: FAT编码 + Wukong特征交互")
    
    # 创建模拟输入
    user_indices = torch.randint(0, num_users, (batch_size,))
    item_indices = torch.randint(0, num_items, (batch_size,))
    history_indices = torch.randint(0, num_items, (batch_size, seq_len))
    history_times = torch.randint(0, 1000, (batch_size, seq_len))
    target_times = torch.randint(1000, 2000, (batch_size,))
    
    # 前向传播
    logits, _ = model(user_indices, item_indices, history_indices,
                      history_times, target_times)
    
    print(f"输入:")
    print(f"  用户索引: {user_indices.shape}")
    print(f"  目标物品: {item_indices.shape}")
    print(f"  历史序列: {history_indices.shape}")
    print(f"输出: {logits.shape} (CTR预测分数)")
    print()


def compare_models():
    """模型对比"""
    print("=" * 60)
    print("模型对比")
    print("=" * 60)
    print()
    print("FATRanker:")
    print("  优势: 强大的特征交互能力，Field-aware设计")
    print("  适用: 特征域关系复杂的场景")
    print()
    print("WukongRanker:")
    print("  优势: 高效的特征压缩和交互，计算效率高")
    print("  适用: 大规模特征域场景")
    print()
    print("HybridFATWukongRanker:")
    print("  优势: 结合FAT的编码能力和Wukong的交互效率")
    print("  适用: 需要强表达力和高效率的平衡场景")
    print()


if __name__ == "__main__":
    print("\n")
    print("*" * 60)
    print("FAT和Wukong高级排序模型使用示例")
    print("*" * 60)
    print()
    
    # 运行各个演示
    demo_fat_block()
    demo_wukong_layer()
    demo_fat_ranker()
    demo_wukong_ranker()
    demo_hybrid_ranker()
    compare_models()
    
    print("=" * 60)
    print("所有演示完成！")
    print("=" * 60)
