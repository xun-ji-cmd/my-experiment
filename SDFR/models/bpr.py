import torch
import torch.nn as nn
from common.abstract_recommender import GeneralRecommender


class BPR(GeneralRecommender):
    def __init__(self, config, dataset):
        super(BPR, self).__init__(config, dataset)

        self.embedding_dim = config['embedding_size']

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_dim)

        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def forward(self):
        return self.user_embedding.weight, self.item_embedding.weight

    def calculate_loss(self, interactions):
        users = interactions[0]
        pos_items = interactions[1]

        # 随机负采样
        neg_items = torch.randint(0, self.n_items, pos_items.shape).to(self.device)

        u_emb = self.user_embedding(users)
        pos_emb = self.item_embedding(pos_items)
        neg_emb = self.item_embedding(neg_items)

        pos_scores = (u_emb * pos_emb).sum(dim=1)
        neg_scores = (u_emb * neg_emb).sum(dim=1)

        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()

        return loss

    def full_sort_predict(self, interaction):
        user = interaction[0]
        u_emb = self.user_embedding(user)
        all_item_emb = self.item_embedding.weight

        scores = torch.matmul(u_emb, all_item_emb.t())
        return scores