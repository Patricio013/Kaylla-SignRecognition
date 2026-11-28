import torch
from torch import nn

from sign_features import FEATURE_DIM


class SignGRU(nn.Module):
    def __init__(self, hidden_size=64, classes=64):
        super().__init__()
        self.gru = nn.GRU(FEATURE_DIM, hidden_size, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden_size * 4, 128), nn.GELU(), nn.Dropout(.25), nn.Linear(128, classes))

    def forward(self, features, observed):
        encoded, _ = self.gru(features)
        mask = observed.unsqueeze(-1)
        mean = (encoded * mask).sum(1) / mask.sum(1).clamp_min(1)
        maximum = encoded.masked_fill(~mask, -1e4).max(1).values
        maximum = torch.where(observed.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
        return self.head(torch.cat([mean, maximum], dim=1))
