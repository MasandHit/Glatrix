"""Small GRU sequence classifier. Small on purpose: trains in minutes on a laptop CPU."""
import torch
import torch.nn as nn


class SignNet(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True,
                          dropout=dropout, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, n_classes))

    def forward(self, x):                 # x: (B, T, D)
        h, _ = self.gru(self.norm(x))
        return self.head(h.mean(dim=1))   # average over time
