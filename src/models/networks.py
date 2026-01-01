import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseMetricModel

class SiameseMLP(BaseMetricModel):
    """
    Advanced Modular Siamese Network using MLP encoder.
    Configurable via hidden_dims list.
    """
    def __init__(self, input_dim, hidden_dims=[128, 32], dropout=0.2):
        super(SiameseMLP, self).__init__(input_dim)
        
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
            
        self.encoder = nn.Sequential(*layers)
        
    def forward(self, x1, x2):
        z1 = self.encoder(x1)
        z2 = self.encoder(x2)
        # Euclidean Distance
        distance = F.pairwise_distance(z1, z2, p=2)
        return distance

    def get_embedding(self, x):
        return self.encoder(x)

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, distance, label):
        loss_contrastive = torch.mean((1-label) * torch.pow(distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2))
        return loss_contrastive