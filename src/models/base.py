import torch
import torch.nn as nn

class BaseMetricModel(nn.Module):
    """
    Abstract base class for metric learning models.
    """
    def __init__(self, input_dim):
        super(BaseMetricModel, self).__init__()
        self.input_dim = input_dim

    def forward(self, x1, x2):
        """
        Should return the distance between x1 and x2 in latent space.
        """
        raise NotImplementedError

    def get_embedding(self, x):
        """
        Return the embedding z = g(x).
        """
        raise NotImplementedError