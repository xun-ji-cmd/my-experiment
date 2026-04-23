import torch
import torch.nn as nn
from common.abstract_recommender import GeneralRecommender


class MF(GeneralRecommender):
    def __init__(self, config, dataset):
        super(MF, self).__init__(config, dataset)

        self.embedding_dim = config['embedding_size']

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_dim)

        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self):
        return self.user_embedding.weight, self.item_embedding.weight

    def calculate_loss(self, interactions):
        users = interactions[0]
        pos_items = interactions[1]

        # 关键修复：随机采样相同数量的负样本
        neg_items = torch.randint(0, self.n_items, pos_items.shape).to(self.device)

        # 提取 Embedding
        u_emb = self.user_embedding(users)
        pos_emb = self.item_embedding(pos_items)
        neg_emb = self.item_embedding(neg_items)

        # 计算正负样本的得分
        pos_scores = (u_emb * pos_emb).sum(dim=1)
        neg_scores = (u_emb * neg_emb).sum(dim=1)

        # 拼接得分 (预测值)
        scores = torch.cat([pos_scores, neg_scores])

        # 拼接标签：正样本为 1，负样本为 0 (真实值)
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])

        # 计算二元交叉熵损失
        loss = self.loss_fn(scores, labels)

        return loss

    def full_sort_predict(self, interaction):
        user = interaction[0]
        u_emb = self.user_embedding(user)
        all_item_emb = self.item_embedding.weight

        scores = torch.matmul(u_emb, all_item_emb.t())
        return scores