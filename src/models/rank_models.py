"""
排序模型：包含 RankMixer, DeepFM, DIN 等深度排序模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RankMixer(nn.Module):
    """
    RankMixer: 基于 Transformer 的排序模型
    使用自注意力机制建模用户历史行为，并通过交叉注意力机制融合目标物品信息
    """
    def __init__(self, num_users, num_items, embedding_dim=64, num_heads=4, num_layers=2, max_seq_len=50, dropout=0.1):
        super(RankMixer, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        # Add 1 for padding token
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=num_items)
        # Use num_items as padding index
        self.padding_idx = num_items
        
        # Positional Embedding for history sequence
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        
        # Time Embedding: project log(time_diff) to embedding_dim
        self.time_proj = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Tanh()
        )
        
        # Transformer Encoder for modeling history interactions
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, 
            nhead=num_heads, 
            dim_feedforward=embedding_dim*4, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Cross Attention: Query = (User + Target Item), Key/Value = History
        self.cross_attention = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads, batch_first=True)
        
        # Prediction Heads
        # We concatenate User, Target Item, and Context Vector (from Attention)
        input_dim = embedding_dim * 3
        
        # CTR Head (Probability)
        self.ctr_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
            # Sigmoid removed for BCEWithLogitsLoss
        )
        
        # Rating Head (Regression)
        self.rating_head = nn.Sequential(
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
        if isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
            
    def forward(self, user_indices, item_indices, history_indices, history_times, target_times, history_mask=None):
        """
        Args:
            user_indices: (batch_size,)
            item_indices: (batch_size,) - Target items
            history_indices: (batch_size, seq_len)
            history_times: (batch_size, seq_len) - Timestamps of history items
            target_times: (batch_size,) - Timestamp of target item
            history_mask: (batch_size, seq_len) - True for padding positions (ignored in attention)
        """
        batch_size, seq_len = history_indices.size()
        
        # 1. Embeddings
        user_emb = self.user_embedding(user_indices) # (B, D)
        item_emb = self.item_embedding(item_indices) # (B, D)
        hist_item_emb = self.item_embedding(history_indices) # (B, L, D)
        
        # 2. Positional Embeddings
        positions = torch.arange(seq_len, device=history_indices.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(positions) # (B, L, D)
        
        # 3. Time Embeddings
        # Calculate time difference: target_time - history_time
        # Use log(delta_t + 1)
        # target_times: (B,) -> (B, 1)
        # Ensure times are long or double for precision during subtraction if they are large timestamps
        
        target_times_u = target_times.unsqueeze(1)
        time_diff = target_times_u - history_times # (B, L)
        
        # Convert to float for log and projection
        time_diff = time_diff.float()
        
        # Clip negative values (shouldn't happen if sorted, but just in case)
        time_diff = torch.clamp(time_diff, min=0)
        log_time_diff = torch.log(time_diff + 1.0).unsqueeze(-1) # (B, L, 1)
        time_emb = self.time_proj(log_time_diff) # (B, L, D)
        
        # 4. History Representation
        # Input to Transformer: Item + Pos + Time
        transformer_input = hist_item_emb + pos_emb + time_emb
        
        # Create key_padding_mask for Transformer
        # PyTorch Transformer expects True for positions to IGNORE
        if history_mask is None:
            # Assume padding_idx is padding index
            key_padding_mask = (history_indices == self.padding_idx)
        else:
            key_padding_mask = history_mask
            
        # Pass through Transformer
        # (B, L, D)
        history_enc = self.transformer(transformer_input, src_key_padding_mask=key_padding_mask)
        
        # 5. Interaction / Cross Attention
        # Query: Combination of User and Target Item
        # We can sum them or concat and project. Let's sum for simplicity as they are in same space.
        query = (user_emb + item_emb).unsqueeze(1) # (B, 1, D)
        
        # MultiheadAttention
        # query: (B, 1, D)
        # key/value: history_enc (B, L, D)
        # key_padding_mask: (B, L)
        attn_output, _ = self.cross_attention(query, history_enc, history_enc, key_padding_mask=key_padding_mask)
        context_vector = attn_output.squeeze(1) # (B, D)
        
        # 6. Prediction Heads
        # Concatenate User, Item, Context
        combined = torch.cat([user_emb, item_emb, context_vector], dim=1) # (B, 3*D)
        
        ctr_prob = self.ctr_head(combined) # (B, 1)
        rating_pred = self.rating_head(combined) # (B, 1)
        
        return ctr_prob, rating_pred


class DeepFM(nn.Module):
    """
    DeepFM: 结合因子分解机和深度神经网络的排序模型
    """
    def __init__(self, num_users, num_items, embedding_dim=64, hidden_layers=[256, 128, 64], dropout=0.5):
        super(DeepFM, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        # item_embedding needs to handle padding index which is num_items
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=num_items)
        
        # FM 1st Order
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))
        
        # Deep Component
        # Inputs: User Emb, Item Emb, Mean History Emb -> 3 * D
        self.input_dim = 3 * embedding_dim
        
        layers = []
        in_dim = self.input_dim
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.deep_layers = nn.Sequential(*layers)
        self.deep_out = nn.Linear(in_dim, 1)
        
    def forward(self, user_indices, item_indices, history_indices, history_times=None, target_times=None, history_mask=None):
        # Embeddings
        user_emb = self.user_embedding(user_indices) # [B, D]
        item_emb = self.item_embedding(item_indices) # [B, D]
        
        # History Mean Pooling
        hist_emb = self.item_embedding(history_indices) # [B, Seq, D]
        if history_mask is not None:
            # mask is True for padding
            mask_float = (~history_mask).float().unsqueeze(-1) # [B, Seq, 1]
            hist_sum = (hist_emb * mask_float).sum(dim=1)
            hist_cnt = mask_float.sum(dim=1)
            hist_cnt = torch.clamp(hist_cnt, min=1.0)
            mean_hist = hist_sum / hist_cnt
        else:
            mean_hist = hist_emb.mean(dim=1)
            
        # Stack for FM: [B, 3, D]
        stacked_emb = torch.stack([user_emb, item_emb, mean_hist], dim=1)
        
        # FM 1st Order
        # Just use user and item bias for simplicity
        fm_1st = self.user_bias(user_indices) + self.item_bias(item_indices) + self.global_bias
        
        # FM 2nd Order
        sum_of_emb = torch.sum(stacked_emb, dim=1)
        sum_of_emb_sq = sum_of_emb.pow(2)
        sum_of_sq_emb = torch.sum(stacked_emb.pow(2), dim=1)
        fm_2nd = 0.5 * torch.sum(sum_of_emb_sq - sum_of_sq_emb, dim=1, keepdim=True)
        
        # Deep
        deep_in = stacked_emb.view(-1, self.input_dim)
        deep_feat = self.deep_layers(deep_in)
        deep_res = self.deep_out(deep_feat)
        
        logits = fm_1st + fm_2nd + deep_res
        return logits, logits


class DIN(nn.Module):
    """
    DIN (Deep Interest Network): 使用注意力机制建模用户多样化兴趣的排序模型
    """
    def __init__(self, num_users, num_items, embedding_dim=64, hidden_layers=[80, 40], dropout=0.5):
        super(DIN, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        # item_embedding needs to handle padding index which is num_items
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=num_items)
        
        # Attention MLP
        # Input: Query(D) + Key(D) + Query-Key(D) + Query*Key(D) = 4*D
        self.attn_mlp = nn.Sequential(
            nn.Linear(4 * embedding_dim, 36),
            nn.Sigmoid(),
            nn.Linear(36, 1)
        )
        
        # MLP for final prediction
        # Input: User(D) + Target Item(D) + User Interest(D) = 3*D
        self.input_dim = 3 * embedding_dim
        
        layers = []
        in_dim = self.input_dim
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(in_dim, hidden_dim))
            # Dice activation is used in DIN, but PReLU is common alternative
            layers.append(nn.PReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.out_layer = nn.Linear(in_dim, 1)
        
    def attention(self, query, keys, keys_mask):
        """
        query: [B, D]
        keys: [B, T, D]
        keys_mask: [B, T] (True for padding)
        """
        B, T, D = keys.size()
        query_expanded = query.unsqueeze(1).expand(B, T, D)
        
        din_all = torch.cat([
            query_expanded,
            keys,
            query_expanded - keys,
            query_expanded * keys
        ], dim=-1) # [B, T, 4D]
        
        scores = self.attn_mlp(din_all).squeeze(-1) # [B, T]
        
        if keys_mask is not None:
            scores = scores.masked_fill(keys_mask, -1e9)
            
        attn_weights = F.softmax(scores, dim=1) # [B, T]
        
        # Weighted sum
        # [B, 1, T] x [B, T, D] -> [B, 1, D]
        output = torch.bmm(attn_weights.unsqueeze(1), keys).squeeze(1)
        return output
        
    def forward(self, user_indices, item_indices, history_indices, history_times=None, target_times=None, history_mask=None):
        user_emb = self.user_embedding(user_indices)
        item_emb = self.item_embedding(item_indices)
        hist_emb = self.item_embedding(history_indices)
        
        user_interest = self.attention(item_emb, hist_emb, history_mask)
        
        concat_input = torch.cat([user_emb, item_emb, user_interest], dim=1)
        
        feat = self.mlp(concat_input)
        logits = self.out_layer(feat)
        
        return logits, logits
