"""
召回模型：包含 BPR-MF, LightGCN 等召回模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BPRMF(nn.Module):
    """
    BPR-MF (Bayesian Personalized Ranking - Matrix Factorization)
    经典的矩阵分解召回模型
    """
    def __init__(self, num_users, num_items, embedding_dim=64):
        super(BPRMF, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # Initialize weights
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        
    def forward(self, user_indices, item_indices):
        """
        Compute scores for user-item pairs.
        """
        user_emb = self.user_embedding(user_indices)
        item_emb = self.item_embedding(item_indices)
        
        # Dot product
        scores = torch.sum(user_emb * item_emb, dim=1)
        return scores
    
    def calculate_loss(self, user_indices, pos_item_indices, neg_item_indices):
        """
        Calculate BPR loss.
        """
        pos_scores = self.forward(user_indices, pos_item_indices)
        neg_scores = self.forward(user_indices, neg_item_indices)
        
        loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        return loss
    
    def predict(self, user_indices, item_indices=None):
        """
        Predict scores for users and items.
        If item_indices is None, predict for all items.
        """
        if item_indices is not None:
            return self.forward(user_indices, item_indices)
        else:
            user_emb = self.user_embedding(user_indices) # (batch_size, dim)
            item_emb = self.item_embedding.weight # (num_items, dim)
            scores = torch.matmul(user_emb, item_emb.t()) # (batch_size, num_items)
            return scores


class LightGCN(nn.Module):
    """
    LightGCN: 轻量级图卷积网络推荐模型
    通过图卷积学习用户和物品的嵌入表示
    """
    def __init__(self, num_users, num_items, embedding_dim=64, n_layers=3):
        """
        LightGCN Model.
        
        Args:
            num_users (int): Number of users.
            num_items (int): Number of items.
            embedding_dim (int): Dimension of embeddings.
            n_layers (int): Number of GCN layers.
        """
        super(LightGCN, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers

        # Initialize embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # Initialize weights
        # LightGCN uses normal distribution with std=0.1
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    def forward(self, adj):
        """
        Forward pass of LightGCN.
        
        Args:
            adj (torch.sparse.FloatTensor): Normalized adjacency matrix of the bipartite graph.
                                            Shape: (num_users + num_items, num_users + num_items)
        
        Returns:
            user_embeddings (torch.Tensor): Final user embeddings.
            item_embeddings (torch.Tensor): Final item embeddings.
        """
        users_emb = self.user_embedding.weight
        items_emb = self.item_embedding.weight
        
        # Concatenate user and item embeddings: [num_users + num_items, embedding_dim]
        all_emb = torch.cat([users_emb, items_emb])
        
        embs = [all_emb]
        
        # Graph Convolution
        for layer in range(self.n_layers):
            # Matrix multiplication with sparse adjacency matrix
            all_emb = torch.sparse.mm(adj, all_emb)
            embs.append(all_emb)
            
        # Layer Combination (Simple mean/sum)
        # Stack embeddings from all layers: [n_layers + 1, num_users + num_items, embedding_dim]
        embs = torch.stack(embs, dim=1)
        
        # Mean pooling
        light_out = torch.mean(embs, dim=1)
        
        # Split back into user and item embeddings
        users, items = torch.split(light_out, [self.num_users, self.num_items])
        
        return users, items

    def get_embedding(self, adj):
        return self.forward(adj)

    def bpr_loss(self, users_emb, pos_items_emb, neg_items_emb):
        """
        Calculate BPR Loss.
        
        Args:
            users_emb (torch.Tensor): User embeddings of shape [batch_size, embedding_dim]
            pos_items_emb (torch.Tensor): Positive item embeddings of shape [batch_size, embedding_dim]
            neg_items_emb (torch.Tensor): Negative item embeddings of shape [batch_size, embedding_dim]
            
        Returns:
            loss (torch.Tensor): BPR loss.
        """
        # Calculate scores
        pos_scores = torch.mul(users_emb, pos_items_emb).sum(dim=1)
        neg_scores = torch.mul(users_emb, neg_items_emb).sum(dim=1)
        
        # BPR Loss: -log(sigmoid(pos_scores - neg_scores))
        loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        
        return loss

    def regularization_loss(self, users_emb_0, pos_items_emb_0, neg_items_emb_0):
        """
        Calculate L2 Regularization Loss on initial embeddings.
        
        Args:
            users_emb_0 (torch.Tensor): Initial user embeddings.
            pos_items_emb_0 (torch.Tensor): Initial positive item embeddings.
            neg_items_emb_0 (torch.Tensor): Initial negative item embeddings.
            
        Returns:
            reg_loss (torch.Tensor): L2 regularization loss.
        """
        reg_loss = (1/2) * (users_emb_0.norm(2).pow(2) + 
                            pos_items_emb_0.norm(2).pow(2) + 
                            neg_items_emb_0.norm(2).pow(2))
        return reg_loss
