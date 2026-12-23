"""Task C scorers using the architectures and category order from the locked runs."""

import torch
from torch import nn
from torch.nn import functional as F


class CategorySubspaces(nn.Module):
    def __init__(self, category_count: int):
        super().__init__()
        self.project = nn.Linear(512, 4 * 64, bias=False)
        self.category = nn.Embedding(category_count, 16)
        self.attention = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))

    def spaces(self, vectors):
        return F.normalize(self.project(vectors).unflatten(-1, (4, 64)), dim=-1)

    def pair(self, left, right, left_category, right_category):
        a, b = self.category(left_category), self.category(right_category)
        a, b = torch.broadcast_tensors(a, b)
        weights = self.attention(torch.cat([a + b, (a - b).abs()], dim=-1)).softmax(-1)
        return ((left * right).sum(-1) * weights).sum(-1)


class CSANet(nn.Module):
    def __init__(self, category_count: int):
        super().__init__()
        self.n_categories = category_count
        self.projection = nn.Linear(512, 64)
        self.masks = nn.Parameter(torch.empty(5, 64))
        self.category_attention = nn.Sequential(
            nn.Linear(2 * category_count, 32), nn.ReLU(), nn.Linear(32, 5)
        )

    def spaces(self, vectors):
        return self.projection(vectors)[..., None, :] * self.masks

    def pair(self, left, right, left_category, right_category):
        categories = torch.broadcast_tensors(left_category, right_category)
        one_hot = [F.one_hot(ids, self.n_categories).to(self.masks.dtype) for ids in categories]
        weights = self.category_attention(torch.cat(one_hot, dim=-1)).softmax(-1)[..., None]
        left = (left * weights).sum(dim=-2)
        right = (right * weights).sum(dim=-2)
        return torch.linalg.vector_norm(left - right, dim=-1)
