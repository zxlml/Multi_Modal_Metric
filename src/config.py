
import torch

class Config:
    # Project Settings
    PROJECT_NAME = "Multimodal_Metric_Learning"
    SEED = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Data Settings
    N_MODALITIES_TOTAL = 5
    FEATURES_PER_MODALITY = 10
    LATENT_DIM = 5
    
    # Model Settings
    INPUT_DIM = None  # Calculated dynamically
    HIDDEN_DIMS = [128, 32]  # Modular architecture: Input -> 128 -> 32
    DROPOUT = 0.2
    
    # Training Settings
    BATCH_SIZE = 128
    LEARNING_RATE = 0.005
    MAX_EPOCHS = 1000
    PATIENCE = 50  # Early stopping patience
    MARGIN = 1.0   # Margin for Contrastive Loss
    
    # Data Generation
    NOISE_LEVEL = 0.1
    
    # Experiment Settings
    SAMPLE_SIZES = [100, 200, 400, 800, 1600, 3200]
    MODALITY_COUNTS = [1, 2, 3, 4, 5]

config = Config()