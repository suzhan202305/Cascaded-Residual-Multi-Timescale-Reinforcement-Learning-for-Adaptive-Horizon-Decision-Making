"""Read a separate semantic logit for each temporal scale."""

import torch
from torch import nn


class ScaleGateReadout(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        hidden_dim = min(feature_dim, 128)
        self.score = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, context, keys):
        context = context.unsqueeze(-2).expand_as(keys)
        return torch.sigmoid(self.score(torch.cat((context, keys), dim=-1)).squeeze(-1))
