import numpy as np

class SyntheticDataGenerator:
    """
    Generates multimodal synthetic data based on theoretical assumptions.
    """
    def __init__(self, n_modalities=5, features_per_modality=10, latent_dim=5, noise_level=0.1):
        self.K = n_modalities
        self.F = features_per_modality
        self.D = latent_dim
        self.noise = noise_level

    def generate(self, n_samples=2000, complementary=True):
        """
        Generates (X, y).
        
        Args:
            complementary (bool): If True, modalities observe disjoint latent parts.
                                  If False, modalities observe full latent space with increasing noise (Redundant).
        """
        # 1. Latent Space Z
        Z = np.random.randn(n_samples, self.D)
        
        # 2. Labels Y based on first 2 dimensions of Z
        y = (np.sum(Z[:, :2], axis=1) > 0).astype(int)
        
        X_list = []
        
        if complementary:
            # Ideal scenario: Modalities complement each other
            split_dim = max(1, self.D // self.K)
            for i in range(self.K):
                start_idx = i * split_dim
                end_idx = (i + 1) * split_dim if i < self.K - 1 else self.D
                z_sub = Z[:, start_idx:end_idx]
                
                # Linear projection
                W = np.random.randn(z_sub.shape[1], self.F)
                signal = np.dot(z_sub, W)
                noise = self.noise * np.random.randn(n_samples, self.F)
                X_list.append(signal + noise)
                
        else:
            # Redundant/Noisy scenario: Modalities overlap
            W_full = np.random.randn(self.D, self.F)
            for i in range(self.K):
                signal = np.dot(Z, W_full)
                # Increasing noise for later modalities
                mod_noise = (self.noise * (1 + i*0.5)) * np.random.randn(n_samples, self.F)
                X_list.append(signal + mod_noise)
        
        X = np.concatenate(X_list, axis=1)
        return X, y