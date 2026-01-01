import torch
from torch.utils.data import Dataset
import numpy as np

class PairwiseDataset(Dataset):
    """
    Base dataset class for Pairwise Metric Learning.
    Converts (X, y) into pairs of (x1, x2, label).
    """
    def __init__(self, X, y, n_pairs=1000):
        self.X = X
        self.y = y
        self.n_pairs = n_pairs
        self.pairs = []
        self.labels = []
        self._generate_pairs()

    def _generate_pairs(self):
        n_samples = self.X.shape[0]
        for _ in range(self.n_pairs):
            idx1, idx2 = np.random.choice(n_samples, 2, replace=False)
            
            # 50% chance for same class (positive pair)
            if np.random.rand() > 0.5:
                label = 1
                cls = self.y[idx1]
                indices = np.where(self.y == cls)[0]
                idx2 = np.random.choice(indices)
                while idx2 == idx1:
                    idx2 = np.random.choice(indices)
            else:
                # Negative pair
                label = 0
                cls1 = self.y[idx1]
                indices = np.where(self.y != cls1)[0]
                idx2 = np.random.choice(indices)
                
            self.pairs.append((idx1, idx2))
            self.labels.append(label)
            
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        i1, i2 = self.pairs[idx]
        label = self.labels[idx]
        return torch.FloatTensor(self.X[i1]), torch.FloatTensor(self.X[i2]), torch.FloatTensor([label])

class RealDataWrapper:
    """
    Wrapper class to adapt real-world numpy arrays to the simulation pipeline.
    """
    @staticmethod
    def load_from_numpy(X, y):
        """
        X: np.ndarray, shape (n_samples, total_features)
        y: np.ndarray, shape (n_samples,)
        """
        return X, y