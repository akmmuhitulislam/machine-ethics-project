# src/model.py

import torch
import torch.nn as nn

class MLPClassifier(nn.Module):
    """
    Simple MLP for binary classification, outputs logits.
    """
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # logit for y=1
        )

    def forward(self, x):
        # x: [batch, input_dim]
        return self.net(x).squeeze(-1)  # [batch]

class PlattCalibrator(nn.Module):
    """
    Platt scaling: p_cal = sigmoid(a * logit + b)
    """
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, logits):
        return torch.sigmoid(self.scale * logits + self.bias)
