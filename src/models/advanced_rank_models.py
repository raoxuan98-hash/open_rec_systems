"""
高级排序模型：包含 FAT (Field-Aware Transformer) 和 Wukong 模块

FAT: From Scaling to Structured Expressivity: Rethinking Transformers for CTR Prediction
Wukong: 基于因子分解机的高效特征交互模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RMSNorm(nn.Module):
    """RMS Normalization"""
    def __init__(self, dim, eps=1e-6):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        # x: [B, ..., dim]
        mean_sq = x.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.rsqrt(mean_sq + self.eps)
        return self.scale * x * rms


class GELU(nn.Module):
    """GELU激活函数"""
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3))))


class FATBlock(nn.Module):
    """
    FAT (Field-Aware Transformer) Block
    
    基于论文 "From Scaling to Structured Expressivity: Rethinking Transformers for CTR Prediction"
    
    核心特点:
    1. Token Bias: 每个field有可学习的偏置向量
    2. Hypernetwork: 动态生成field-specific投影矩阵
    3. Basis矩阵: 共享的basis矩阵通过系数组合
    4. Field-Pair Modulation: 可学习的field pair权重
    
    Args:
        d_model: 模型维度D
        num_heads: attention head数量H
        num_basis: basis矩阵数量M
        meta_emb_dim: meta-embedding维度k
        ffn_ratio: FFN中间层维度倍数
        dropout: dropout概率
        use_topk_sparse: 是否使用Top-K稀疏
        topk_k: Top-K稀疏度
    """
    def __init__(self, d_model, num_heads=8, num_basis=8, meta_emb_dim=16,
                 ffn_ratio=2, dropout=0.1, use_topk_sparse=False, topk_k=4):
        super(FATBlock, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_basis = num_basis
        self.meta_emb_dim = meta_emb_dim
        self.use_topk_sparse = use_topk_sparse
        self.topk_k = topk_k
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.head_dim = d_model // num_heads
        self.ffn_dim = d_model * ffn_ratio
        
        # Token Bias: 可学习的token偏置 [T, D] - 在forward中根据输入大小动态创建或截取
        self.token_bias = None
        self.token_bias_initialized = False
        
        # Pre-Norm
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        
        # FAT Attention
        # Hypernetwork: meta_emb -> basis coefficients
        self.hypernet = nn.Linear(meta_emb_dim, num_basis)
        
        # Basis matrices: [H, M, D, E]
        self.basis_Q = nn.Parameter(torch.randn(num_heads, num_basis, d_model, self.head_dim) * 0.02)
        self.basis_K = nn.Parameter(torch.randn(num_heads, num_basis, d_model, self.head_dim) * 0.02)
        self.basis_V = nn.Parameter(torch.randn(num_heads, num_basis, d_model, self.head_dim) * 0.02)
        
        # Meta-embedding: [max_tokens, meta_emb_dim] - 动态调整
        self.max_tokens = 256
        self.meta_embedding = nn.Parameter(torch.randn(self.max_tokens, meta_emb_dim) * 0.02)
        
        # Field-Pair Modulation
        self.field_pair_logits = nn.Parameter(torch.zeros(num_heads, self.max_tokens, self.max_tokens))
        self.field_pair_temp = nn.Parameter(torch.ones(1))
        
        # FFN
        self.ffn_up = nn.Linear(d_model, self.ffn_dim)
        self.ffn_down = nn.Linear(self.ffn_dim, d_model)
        self.gelu = GELU()
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Args:
            x: [B, T, D] 输入特征
        Returns:
            output: [B, T, D] 输出特征
            attn_weights: [B, H, T, T] attention权重
        """
        B, T, D = x.size()
        H = self.num_heads
        M = self.num_basis
        k = self.meta_emb_dim
        E = self.head_dim
        
        # Initialize token_bias if needed
        if self.token_bias is None or self.token_bias.size(0) < T:
            # Create or extend token_bias
            if self.token_bias is None:
                self.token_bias = nn.Parameter(torch.zeros(T, D))
            else:
                # Extend existing token_bias
                old_T = self.token_bias.size(0)
                if T > old_T:
                    new_bias = torch.zeros(T - old_T, D, device=x.device)
                    self.token_bias = nn.Parameter(torch.cat([self.token_bias, new_bias], dim=0))
        
        # Step 0: Add token bias
        token_bias_slice = self.token_bias[:T, :]
        x_biased = x + token_bias_slice.unsqueeze(0)  # [B, T, D]
        
        # FAT Attention
        x_norm = self.norm1(x_biased)  # Pre-Norm
        
        # Hypernetwork: generate basis coefficients
        meta_emb_slice = self.meta_embedding[:T, :]  # [T, k]
        s = F.softmax(self.hypernet(meta_emb_slice), dim=-1)  # [T, M]
        
        # Top-K sparse (if enabled)
        if self.use_topk_sparse and self.topk_k < M:
            topk_values, topk_indices = torch.topk(s, k=self.topk_k, dim=-1)
            mask = torch.zeros_like(s)
            mask.scatter_(1, topk_indices, 1.0)
            s = s * mask
            s = s / (s.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Combine basis matrices: [H, T, D, E]
        W_Q = torch.einsum('tm,hmdk->htdk', s, self.basis_Q)  # [H, T, D, E]
        W_K = torch.einsum('tm,hmdk->htdk', s, self.basis_K)
        W_V = torch.einsum('tm,hmdk->htdk', s, self.basis_V)
        
        # Field-aware projection
        # W_Q: [H, T, D, E], x_norm: [B, T, D]
        # We need to project each token with its corresponding projection matrix
        Q = torch.einsum('btd,htde->bhte', x_norm, W_Q)  # [B, H, T, E]
        K = torch.einsum('btd,htde->bhte', x_norm, W_K)
        V = torch.einsum('btd,htde->bhte', x_norm, W_V)
        
        # Attention scores
        S = torch.einsum('bhti,bhji->bhtj', Q, K) / math.sqrt(E)  # [B, H, T, T]
        
        # Field-Pair Modulation
        field_pair_logits_slice = self.field_pair_logits[:, :T, :T]  # [H, T, T]
        A = 2.0 * torch.sigmoid(field_pair_logits_slice / (self.field_pair_temp + 1e-8))  # [H, T, T]
        S_tilde = S * A.unsqueeze(0)  # [B, H, T, T]
        
        attn_weights = F.softmax(S_tilde, dim=-1)  # [B, H, T, T]
        attn_weights = self.dropout(attn_weights)
        
        # Weighted sum
        attn_out = torch.einsum('bhtj,bhje->bhte', attn_weights, V)  # [B, H, T, E]
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)  # [B, T, D]
        attn_out = self.dropout(attn_out)
        
        # First residual
        x_attn = x_biased + attn_out
        
        # FFN
        x_attn_norm = self.norm2(x_attn)  # Pre-Norm
        ffn_hidden = self.ffn_up(x_attn_norm)
        ffn_hidden = self.gelu(ffn_hidden)
        ffn_out = self.ffn_down(ffn_hidden)
        ffn_out = self.dropout(ffn_out)
        
        # Second residual
        output = x_attn + ffn_out
        
        return output, attn_weights


class FATBackbone(nn.Module):
    """
    多层FAT Block堆叠
    
    Args:
        d_model: 模型维度
        num_blocks: FAT Block层数
        num_heads: attention head数量
        num_basis: basis矩阵数量
        meta_emb_dim: meta-embedding维度
        ffn_ratio: FFN中间层维度倍数
        dropout: dropout概率
    """
    def __init__(self, d_model, num_blocks=2, num_heads=8, num_basis=8,
                 meta_emb_dim=16, ffn_ratio=2, dropout=0.1):
        super(FATBackbone, self).__init__()
        self.blocks = nn.ModuleList([
            FATBlock(d_model, num_heads, num_basis, meta_emb_dim, ffn_ratio, dropout)
            for _ in range(num_blocks)
        ])
    
    def forward(self, x):
        """
        Args:
            x: [B, T, D] 输入特征
        Returns:
            output: [B, T, D] 最终输出
            all_attn_weights: list of [B, H, T, T]
        """
        all_attn_weights = []
        for block in self.blocks:
            x, attn_weights = block(x)
            all_attn_weights.append(attn_weights)
        return x, all_attn_weights


class LinearCompressBlock(nn.Module):
    """
    Linear Compress Block (LCB)
    通过线性变换压缩特征域数量
    
    Args:
        dim_emb: 嵌入维度
        num_emb_in: 输入特征域数量
        num_emb_out: 输出特征域数量
    """
    def __init__(self, dim_emb, num_emb_in, num_emb_out):
        super(LinearCompressBlock, self).__init__()
        self.dim_emb = dim_emb
        self.num_emb_in = num_emb_in
        self.num_emb_out = num_emb_out
        
        # Weight: [num_emb_in, num_emb_out]
        self.weight = nn.Parameter(torch.randn(num_emb_in, num_emb_out) * 
                                   math.sqrt(2.0 / (num_emb_in + num_emb_out)))
    
    def forward(self, inputs):
        """
        Args:
            inputs: [B, num_emb_in, dim_emb]
        Returns:
            outputs: [B, num_emb_out, dim_emb]
        """
        # (B, num_emb_in, dim_emb) -> (B, dim_emb, num_emb_in)
        x = inputs.transpose(1, 2)
        # (B, dim_emb, num_emb_in) @ (num_emb_in, num_emb_out) -> (B, dim_emb, num_emb_out)
        x = torch.matmul(x, self.weight)
        # (B, dim_emb, num_emb_out) -> (B, num_emb_out, dim_emb)
        outputs = x.transpose(1, 2)
        return outputs


class FactorizationMachineBlock(nn.Module):
    """
    Factorization Machine Block (FMB)
    基于因子分解机的特征交互模块
    
    Args:
        token_num: 输入token数量n
        token_dim: token维度d
        num_emb_out: 输出特征域数量
        rank: 低秩矩阵的秩k
        dim_hidden: MLP隐藏层维度
        dropout: dropout概率
    """
    def __init__(self, token_num, token_dim, num_emb_out, rank, dim_hidden, dropout=0.1):
        super(FactorizationMachineBlock, self).__init__()
        self.token_num = token_num
        self.token_dim = token_dim
        self.num_emb_out = num_emb_out
        self.rank = rank
        self.dim_hidden = dim_hidden
        
        # Projection matrix Y: [token_num, rank]
        self.weight = nn.Parameter(torch.randn(token_num, rank) * 
                                   math.sqrt(2.0 / (token_num + rank)))
        
        # RMS Norm
        self.norm = RMSNorm(token_num * rank)
        
        # MLP
        self.mlp_hidden = nn.Linear(token_num * rank, dim_hidden)
        self.mlp_out = nn.Linear(dim_hidden, num_emb_out * token_dim)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, inputs):
        """
        Args:
            inputs: [B, token_num, token_dim]
        Returns:
            outputs: [B, num_emb_out, token_dim]
        """
        # Step 1: X^T @ Y
        # inputs: [B, token_num, token_dim], token_num = n, token_dim = d
        # weight: [token_num, rank], rank = k
        # x_t_y: [B, token_dim, rank] = [B, d, k]
        # einsum: b n d, n k -> b d k
        x_t_y = torch.einsum('bnd,nk->bdk', inputs, self.weight)
        
        # Step 2: X @ (X^T @ Y)
        # inputs: [B, token_num, token_dim] = [B, n, d]
        # x_t_y: [B, token_dim, rank] = [B, d, k]
        # outputs: [B, token_num, rank] = [B, n, k]
        outputs = torch.matmul(inputs, x_t_y)
        
        # Flatten: [B, token_num * rank]
        outputs = outputs.reshape(outputs.size(0), -1)
        
        # RMS Norm
        outputs = self.norm(outputs)
        
        # MLP
        outputs = self.mlp_hidden(outputs)
        outputs = self.relu(outputs)
        outputs = self.dropout(outputs)
        outputs = self.mlp_out(outputs)
        
        # Reshape: [B, num_emb_out, token_dim]
        outputs = outputs.view(-1, self.num_emb_out, self.token_dim)
        
        return outputs


class WukongLayer(nn.Module):
    """
    Wukong Layer: 组合LCB和FMB的特征交互层
    
    Args:
        dim_emb: 嵌入维度
        num_emb_in: 输入特征域数量
        num_emb_lcb: LCB输出特征域数量
        num_emb_fmb: FMB输出特征域数量
        rank_fmb: FMB低秩矩阵的秩
        dim_hidden: FMB内部MLP隐藏层维度
        dropout: dropout概率
    """
    def __init__(self, dim_emb, num_emb_in, num_emb_lcb, num_emb_fmb, 
                 rank_fmb, dim_hidden, dropout=0.1):
        super(WukongLayer, self).__init__()
        self.dim_emb = dim_emb
        self.num_emb_in = num_emb_in
        self.num_emb_lcb = num_emb_lcb
        self.num_emb_fmb = num_emb_fmb
        
        # LCB
        self.lcb = LinearCompressBlock(dim_emb, num_emb_in, num_emb_lcb)
        
        # FMB
        self.fmb = FactorizationMachineBlock(num_emb_in, dim_emb, num_emb_fmb, 
                                             rank_fmb, dim_hidden, dropout)
        
        # Residual projection (if needed)
        num_emb_out = num_emb_lcb + num_emb_fmb
        if num_emb_in != num_emb_out:
            self.residual_proj = nn.Linear(num_emb_in, num_emb_out, bias=False)
        else:
            self.residual_proj = None
        
        # RMS Norm
        self.norm = RMSNorm(dim_emb)
    
    def forward(self, inputs):
        """
        Args:
            inputs: [B, num_emb_in, dim_emb]
        Returns:
            outputs: [B, num_emb_lcb + num_emb_fmb, dim_emb]
        """
        # LCB
        lcb_out = self.lcb(inputs)  # [B, num_emb_lcb, dim_emb]
        
        # FMB
        fmb_out = self.fmb(inputs)  # [B, num_emb_fmb, dim_emb]
        
        # Concatenate
        outputs = torch.cat([fmb_out, lcb_out], dim=1)  # [B, num_emb_out, dim_emb]
        
        # Residual
        if self.residual_proj is not None:
            # (B, num_emb_in, dim_emb) -> (B, dim_emb, num_emb_in)
            res = inputs.transpose(1, 2)
            # (B, dim_emb, num_emb_in) @ (num_emb_in, num_emb_out) -> (B, dim_emb, num_emb_out)
            res = torch.matmul(res, self.residual_proj.weight.t())
            # (B, dim_emb, num_emb_out) -> (B, num_emb_out, dim_emb)
            res = res.transpose(1, 2)
        else:
            res = inputs
        
        outputs = outputs + res
        outputs = self.norm(outputs)
        
        return outputs


class WukongBackbone(nn.Module):
    """
    多层Wukong Layer堆叠
    
    Args:
        dim_emb: 嵌入维度
        num_layers: 层数
        num_emb: 特征域数量（输入=输出）
        num_emb_lcb: LCB输出特征域数量
        num_emb_fmb: FMB输出特征域数量
        rank_fmb: FMB低秩矩阵的秩
        dim_hidden: FMB内部MLP隐藏层维度
        dropout: dropout概率
    """
    def __init__(self, dim_emb, num_layers=4, num_emb=32,
                 num_emb_lcb=16, num_emb_fmb=16, rank_fmb=24, dim_hidden=1024, dropout=0.1):
        super(WukongBackbone, self).__init__()
        self.num_layers = num_layers
        
        # First layer: num_emb -> (num_emb_lcb + num_emb_fmb)
        # Subsequent layers: (num_emb_lcb + num_emb_fmb) -> (num_emb_lcb + num_emb_fmb)
        num_emb_out = num_emb_lcb + num_emb_fmb
        
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                layer = WukongLayer(dim_emb, num_emb, num_emb_lcb, num_emb_fmb,
                                   rank_fmb, dim_hidden, dropout)
            else:
                layer = WukongLayer(dim_emb, num_emb_out, num_emb_lcb, num_emb_fmb,
                                   rank_fmb, dim_hidden, dropout)
            self.layers.append(layer)
    
    def forward(self, x):
        """
        Args:
            x: [B, num_emb, dim_emb]
        Returns:
            output: [B, num_emb_out, dim_emb]
        """
        for layer in self.layers:
            x = layer(x)
        return x


class FATRanker(nn.Module):
    """
    基于FAT (Field-Aware Transformer) 的排序模型
    
    Args:
        num_users: 用户数量
        num_items: 物品数量
        embedding_dim: 嵌入维度
        num_heads: attention head数量
        num_basis: basis矩阵数量
        num_blocks: FAT Block层数
        max_seq_len: 最大序列长度
        dropout: dropout概率
    """
    def __init__(self, num_users, num_items, embedding_dim=64, 
                 num_heads=8, num_basis=8, num_blocks=2, max_seq_len=50, dropout=0.1):
        super(FATRanker, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=num_items)
        self.padding_idx = num_items
        
        # Positional Embedding
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        
        # Time projection
        self.time_proj = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Tanh()
        )
        
        # Feature projection for history items
        self.feature_proj = nn.Linear(embedding_dim, embedding_dim)
        
        # FAT Backbone
        self.fat_backbone = FATBackbone(
            d_model=embedding_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_basis=num_basis,
            meta_emb_dim=16,
            ffn_ratio=2,
            dropout=dropout
        )
        
        # Prediction Head
        input_dim = embedding_dim * 3  # user + item + pooled_history
        self.pred_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
    
    def forward(self, user_indices, item_indices, history_indices, history_times, target_times, history_mask=None):
        """
        Args:
            user_indices: (batch_size,)
            item_indices: (batch_size,) - Target items
            history_indices: (batch_size, seq_len)
            history_times: (batch_size, seq_len)
            target_times: (batch_size,)
            history_mask: (batch_size, seq_len) - True for padding positions
        """
        batch_size, seq_len = history_indices.size()
        
        # 1. Embeddings
        user_emb = self.user_embedding(user_indices)  # (B, D)
        item_emb = self.item_embedding(item_indices)  # (B, D)
        hist_item_emb = self.item_embedding(history_indices)  # (B, L, D)
        
        # 2. Positional Embeddings
        positions = torch.arange(seq_len, device=history_indices.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(positions)  # (B, L, D)
        
        # 3. Time Embeddings
        target_times_u = target_times.unsqueeze(1)
        time_diff = target_times_u - history_times  # (B, L)
        time_diff = time_diff.float()
        time_diff = torch.clamp(time_diff, min=0)
        log_time_diff = torch.log(time_diff + 1.0).unsqueeze(-1)  # (B, L, 1)
        time_emb = self.time_proj(log_time_diff)  # (B, L, D)
        
        # 4. Combine embeddings
        features = hist_item_emb + pos_emb + time_emb  # (B, L, D)
        features = self.feature_proj(features)
        
        # 5. FAT Backbone
        fat_out, _ = self.fat_backbone(features)  # (B, L, D)
        
        # 6. Pooling (mean pooling with mask)
        if history_mask is not None:
            mask_float = (~history_mask).float().unsqueeze(-1)  # (B, L, 1)
            hist_pooled = (fat_out * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1.0)
        else:
            hist_pooled = fat_out.mean(dim=1)
        
        # 7. Prediction
        combined = torch.cat([user_emb, item_emb, hist_pooled], dim=1)  # (B, 3*D)
        logits = self.pred_head(combined)  # (B, 1)
        
        return logits, logits


class WukongRanker(nn.Module):
    """
    基于Wukong的排序模型
    
    Args:
        num_users: 用户数量
        num_items: 物品数量
        embedding_dim: 嵌入维度
        num_layers: Wukong层数
        num_emb_lcb: LCB输出特征域数量
        num_emb_fmb: FMB输出特征域数量
        rank_fmb: FMB低秩矩阵的秩
        dim_hidden: FMB内部MLP隐藏层维度
        max_seq_len: 最大序列长度
        dropout: dropout概率
    """
    def __init__(self, num_users, num_items, embedding_dim=64, num_layers=4,
                 num_emb_lcb=16, num_emb_fmb=16, rank_fmb=24, dim_hidden=1024,
                 max_seq_len=50, dropout=0.1):
        super(WukongRanker, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=num_items)
        self.padding_idx = num_items
        
        # Positional Embedding
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        
        # Time projection
        self.time_proj = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Tanh()
        )
        
        # Feature projection
        self.feature_proj = nn.Linear(embedding_dim, embedding_dim)
        
        # Wukong Backbone - 使用固定的max_seq_len作为输入token数量
        self.wukong_backbone = WukongBackbone(
            dim_emb=embedding_dim,
            num_layers=num_layers,
            num_emb=max_seq_len,
            num_emb_lcb=num_emb_lcb,
            num_emb_fmb=num_emb_fmb,
            rank_fmb=rank_fmb,
            dim_hidden=dim_hidden,
            dropout=dropout
        )
        
        # Output dimension after Wukong
        self.wukong_output_len = num_emb_lcb + num_emb_fmb
        
        # Prediction Head
        input_dim = embedding_dim * 3  # user + item + pooled_history
        self.pred_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
    
    def _pad_or_truncate_sequence(self, tensor, target_len, pad_value=0):
        """将序列填充或截断到目标长度"""
        batch_size, seq_len = tensor.shape[:2]
        if seq_len > target_len:
            # 截断
            return tensor[:, :target_len]
        elif seq_len < target_len:
            # 填充
            pad_shape = list(tensor.shape)
            pad_shape[1] = target_len - seq_len
            pad_tensor = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
            return torch.cat([tensor, pad_tensor], dim=1)
        return tensor
    
    def forward(self, user_indices, item_indices, history_indices, history_times, target_times, history_mask=None):
        """
        Args:
            user_indices: (batch_size,)
            item_indices: (batch_size,) - Target items
            history_indices: (batch_size, seq_len)
            history_times: (batch_size, seq_len)
            target_times: (batch_size,)
            history_mask: (batch_size, seq_len) - True for padding positions
        """
        batch_size, seq_len = history_indices.size()
        
        # 1. Embeddings
        user_emb = self.user_embedding(user_indices)  # (B, D)
        item_emb = self.item_embedding(item_indices)  # (B, D)
        hist_item_emb = self.item_embedding(history_indices)  # (B, L, D)
        
        # 2. Positional Embeddings
        positions = torch.arange(seq_len, device=history_indices.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(positions)  # (B, L, D)
        
        # 3. Time Embeddings
        target_times_u = target_times.unsqueeze(1)
        time_diff = target_times_u - history_times  # (B, L)
        time_diff = time_diff.float()
        time_diff = torch.clamp(time_diff, min=0)
        log_time_diff = torch.log(time_diff + 1.0).unsqueeze(-1)  # (B, L, 1)
        time_emb = self.time_proj(log_time_diff)  # (B, L, D)
        
        # 4. Combine embeddings
        features = hist_item_emb + pos_emb + time_emb  # (B, L, D)
        features = self.feature_proj(features)
        
        # 5. Pad or truncate to max_seq_len
        features = self._pad_or_truncate_sequence(features, self.max_seq_len, pad_value=0)
        
        # 6. Wukong Backbone
        wukong_out = self.wukong_backbone(features)  # (B, num_emb_out, D)
        
        # 7. Pooling (mean pooling)
        hist_pooled = wukong_out.mean(dim=1)  # (B, D)
        
        # 8. Prediction
        combined = torch.cat([user_emb, item_emb, hist_pooled], dim=1)  # (B, 3*D)
        logits = self.pred_head(combined)  # (B, 1)
        
        return logits, logits


class HybridFATWukongRanker(nn.Module):
    """
    混合FAT和Wukong的排序模型
    使用FAT进行初始特征编码，Wukong进行特征交互
    
    Args:
        num_users: 用户数量
        num_items: 物品数量
        embedding_dim: 嵌入维度
        fat_num_blocks: FAT Block层数
        fat_num_heads: FAT attention head数量
        fat_num_basis: FAT basis矩阵数量
        wukong_num_layers: Wukong层数
        wukong_num_emb_lcb: LCB输出特征域数量
        wukong_num_emb_fmb: FMB输出特征域数量
        wukong_rank_fmb: FMB低秩矩阵的秩
        wukong_dim_hidden: FMB内部MLP隐藏层维度
        max_seq_len: 最大序列长度
        dropout: dropout概率
    """
    def __init__(self, num_users, num_items, embedding_dim=64,
                 fat_num_blocks=2, fat_num_heads=8, fat_num_basis=8,
                 wukong_num_layers=2, wukong_num_emb_lcb=8, wukong_num_emb_fmb=8,
                 wukong_rank_fmb=16, wukong_dim_hidden=512,
                 max_seq_len=50, dropout=0.1):
        super(HybridFATWukongRanker, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=num_items)
        self.padding_idx = num_items
        
        # Positional Embedding
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        
        # Time projection
        self.time_proj = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Tanh()
        )
        
        # Feature projection
        self.feature_proj = nn.Linear(embedding_dim, embedding_dim)
        
        # FAT Backbone (encoder)
        self.fat_backbone = FATBackbone(
            d_model=embedding_dim,
            num_blocks=fat_num_blocks,
            num_heads=fat_num_heads,
            num_basis=fat_num_basis,
            meta_emb_dim=16,
            ffn_ratio=2,
            dropout=dropout
        )
        
        # Wukong Backbone (feature interaction)
        self.wukong_backbone = WukongBackbone(
            dim_emb=embedding_dim,
            num_layers=wukong_num_layers,
            num_emb=max_seq_len,
            num_emb_lcb=wukong_num_emb_lcb,
            num_emb_fmb=wukong_num_emb_fmb,
            rank_fmb=wukong_rank_fmb,
            dim_hidden=wukong_dim_hidden,
            dropout=dropout
        )
        
        # Prediction Head
        input_dim = embedding_dim * 3
        self.pred_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
    
    def _pad_or_truncate_sequence(self, tensor, target_len, pad_value=0):
        """将序列填充或截断到目标长度"""
        batch_size, seq_len = tensor.shape[:2]
        if seq_len > target_len:
            # 截断
            return tensor[:, :target_len]
        elif seq_len < target_len:
            # 填充
            pad_shape = list(tensor.shape)
            pad_shape[1] = target_len - seq_len
            pad_tensor = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
            return torch.cat([tensor, pad_tensor], dim=1)
        return tensor
    
    def forward(self, user_indices, item_indices, history_indices, history_times, target_times, history_mask=None):
        """
        Args:
            user_indices: (batch_size,)
            item_indices: (batch_size,) - Target items
            history_indices: (batch_size, seq_len)
            history_times: (batch_size, seq_len)
            target_times: (batch_size,)
            history_mask: (batch_size, seq_len) - True for padding positions
        """
        batch_size, seq_len = history_indices.size()
        
        # 1. Embeddings
        user_emb = self.user_embedding(user_indices)  # (B, D)
        item_emb = self.item_embedding(item_indices)  # (B, D)
        hist_item_emb = self.item_embedding(history_indices)  # (B, L, D)
        
        # 2. Positional Embeddings
        positions = torch.arange(seq_len, device=history_indices.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(positions)  # (B, L, D)
        
        # 3. Time Embeddings
        target_times_u = target_times.unsqueeze(1)
        time_diff = target_times_u - history_times  # (B, L)
        time_diff = time_diff.float()
        time_diff = torch.clamp(time_diff, min=0)
        log_time_diff = torch.log(time_diff + 1.0).unsqueeze(-1)  # (B, L, 1)
        time_emb = self.time_proj(log_time_diff)  # (B, L, D)
        
        # 4. Combine embeddings
        features = hist_item_emb + pos_emb + time_emb  # (B, L, D)
        features = self.feature_proj(features)
        
        # 5. Pad or truncate to max_seq_len
        features = self._pad_or_truncate_sequence(features, self.max_seq_len, pad_value=0)
        
        # 6. FAT Encoding
        fat_out, _ = self.fat_backbone(features)  # (B, L, D)
        
        # 7. Wukong Feature Interaction
        wukong_out = self.wukong_backbone(fat_out)  # (B, num_emb_out, D)
        
        # 8. Pooling
        hist_pooled = wukong_out.mean(dim=1)  # (B, D)
        
        # 9. Prediction
        combined = torch.cat([user_emb, item_emb, hist_pooled], dim=1)  # (B, 3*D)
        logits = self.pred_head(combined)  # (B, 1)
        
        return logits, logits
