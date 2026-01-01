import os
import sys
import wandb
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

# Add src to path (optional if running from root, but good practice)
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# [CORRECTED IMPORT] Import the 'config' instance directly from the module
from src.config import config 

from src.data.synthetic import SyntheticDataGenerator
from src.data.base import PairwiseDataset
from src.models.networks import SiameseMLP
from src.utils.trainer import train_model
from src.utils.metrics import calculate_test_loss, calculate_risk_reduction

def ensure_results_dir():
    if not os.path.exists("results"):
        os.makedirs("results")

def save_result_to_file(filename, content):
    ensure_results_dir()
    with open(f"results/{filename}", "a") as f:
        f.write(content + "\n")

def prepare_data_splits(X, y, test_size=0.3, val_size_from_train=0.2, random_state=42):
    """
    Helper to split data into Train, Val, Test.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size_from_train, random_state=random_state)
    
    scaler = StandardScaler()
    # Fit scaler only on training data
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def run_experiment_suite():
    # Initialize WandB
    # Now config.PROJECT_NAME works because 'config' is the instance object
    wandb.init(project=config.PROJECT_NAME, config=config.__dict__)
    
    # Initialize Synthetic Generator
    generator = SyntheticDataGenerator(
        n_modalities=config.N_MODALITIES_TOTAL, 
        features_per_modality=config.FEATURES_PER_MODALITY,
        latent_dim=config.LATENT_DIM,
        noise_level=config.NOISE_LEVEL
    )
    
    # Large pool of data for sampling experiments
    X_pool, y_pool = generator.generate(n_samples=5000, complementary=True)
    X_train_pool, _, X_test_fixed, y_train_pool, _, y_test_fixed = prepare_data_splits(X_pool, y_pool)
    
    # ----------------------------------------
    # Exp A: Theorem 1 (Empirical Risk vs Modalities)
    # ----------------------------------------
    print("--- Running Exp A ---")
    save_result_to_file("exp_a.txt", "Modalities,TrainLoss")
    
    for k in config.MODALITY_COUNTS:
        # Generate fresh data for consistency or use a fixed subset
        X, y = generator.generate(n_samples=2000, complementary=True)
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_data_splits(X, y)
        
        current_input_dim = k * config.FEATURES_PER_MODALITY
        model = SiameseMLP(input_dim=current_input_dim, hidden_dims=config.HIDDEN_DIMS, dropout=config.DROPOUT)
        
        train_loader = DataLoader(PairwiseDataset(X_tr[:, :current_input_dim], y_tr), batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(PairwiseDataset(X_va[:, :current_input_dim], y_va), batch_size=config.BATCH_SIZE, shuffle=False)
        
        loss = train_model(model, train_loader, val_loader, config)
        
        log_str = f"{k},{loss:.6f}"
        print(f"Exp A: {log_str}")
        save_result_to_file("exp_a.txt", log_str)
        wandb.log({"Exp A: K": k, "Exp A: Loss": loss})

    # ----------------------------------------
    # Exp B: Theorem 5 (Convergence Rate)
    # ----------------------------------------
    print("--- Running Exp B ---")
    save_result_to_file("exp_b.txt", "SampleSize,TestLoss")
    
    for n in config.SAMPLE_SIZES:
        X_sub = X_train_pool[:n]
        y_sub = y_train_pool[:n]
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_data_splits(X_sub, y_sub)
        
        current_input_dim = 3 * config.FEATURES_PER_MODALITY # Fixed 3 modalities
        model = SiameseMLP(input_dim=current_input_dim, hidden_dims=config.HIDDEN_DIMS, dropout=config.DROPOUT)
        
        train_loader = DataLoader(PairwiseDataset(X_tr[:, :current_input_dim], y_tr), batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(PairwiseDataset(X_va[:, :current_input_dim], y_va), batch_size=config.BATCH_SIZE, shuffle=False)
        
        # Train
        train_model(model, train_loader, val_loader, config)
        
        # Test
        test_loader = DataLoader(PairwiseDataset(X_te[:, :current_input_dim], y_te), batch_size=config.BATCH_SIZE, shuffle=False)
        test_loss = calculate_test_loss(model, test_loader, config)
        
        log_str = f"{n},{test_loss:.6f}"
        print(f"Exp B: {log_str}")
        save_result_to_file("exp_b.txt", log_str)
        wandb.log({"Exp B: N": n, "Exp B: TestLoss": test_loss})

    # ----------------------------------------
    # Exp C: Abstract (Complementarity vs Redundancy)
    # ----------------------------------------
    print("--- Running Exp C ---")
    save_result_to_file("exp_c.txt", "K,Type,Loss")
    
    for k in config.MODALITY_COUNTS:
        # Complementary
        X_comp, y_comp = generator.generate(n_samples=2000, complementary=True)
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_data_splits(X_comp, y_comp)
        d_in = k * config.FEATURES_PER_MODALITY
        
        model_c = SiameseMLP(input_dim=d_in, hidden_dims=config.HIDDEN_DIMS)
        train_loader_c = DataLoader(PairwiseDataset(X_tr[:, :d_in], y_tr), batch_size=config.BATCH_SIZE)
        val_loader_c = DataLoader(PairwiseDataset(X_va[:, :d_in], y_va), batch_size=config.BATCH_SIZE)
        loss_c = train_model(model_c, train_loader_c, val_loader_c, config)
        
        log_c = f"{k},Complementary,{loss_c:.6f}"
        print(log_c)
        save_result_to_file("exp_c.txt", log_c)
        
        # Redundant
        X_red, y_red = generator.generate(n_samples=2000, complementary=False)
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_data_splits(X_red, y_red)
        
        model_r = SiameseMLP(input_dim=d_in, hidden_dims=config.HIDDEN_DIMS)
        train_loader_r = DataLoader(PairwiseDataset(X_tr[:, :d_in], y_tr), batch_size=config.BATCH_SIZE)
        val_loader_r = DataLoader(PairwiseDataset(X_va[:, :d_in], y_va), batch_size=config.BATCH_SIZE)
        loss_r = train_model(model_r, train_loader_r, val_loader_r, config)
        
        log_r = f"{k},Redundant,{loss_r:.6f}"
        print(log_r)
        save_result_to_file("exp_c.txt", log_r)
        
        wandb.log({f"Exp C: Comp_K{k}": loss_c, f"Exp C: Red_K{k}": loss_r})

    # ----------------------------------------
    # Exp D: Theorem 6 (Risk Reduction vs Sample Size)
    # ----------------------------------------
    print("--- Running Exp D ---")
    save_result_to_file("exp_d.txt", "SampleSize,RiskReduction")
    
    for n in config.SAMPLE_SIZES:
        X_sub = X_train_pool[:n]
        y_sub = y_train_pool[:n]
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_data_splits(X_sub, y_sub)
        
        # Single Modality (N)
        d_in_1 = 1 * config.FEATURES_PER_MODALITY
        model_1 = SiameseMLP(input_dim=d_in_1, hidden_dims=config.HIDDEN_DIMS)
        train_loader_1 = DataLoader(PairwiseDataset(X_tr[:, :d_in_1], y_tr), batch_size=config.BATCH_SIZE)
        val_loader_1 = DataLoader(PairwiseDataset(X_va[:, :d_in_1], y_va), batch_size=config.BATCH_SIZE)
        loss_N = train_model(model_1, train_loader_1, val_loader_1, config)
        
        # Multi Modality (M=3)
        d_in_3 = 3 * config.FEATURES_PER_MODALITY
        model_3 = SiameseMLP(input_dim=d_in_3, hidden_dims=config.HIDDEN_DIMS)
        train_loader_3 = DataLoader(PairwiseDataset(X_tr[:, :d_in_3], y_tr), batch_size=config.BATCH_SIZE)
        val_loader_3 = DataLoader(PairwiseDataset(X_va[:, :d_in_3], y_va), batch_size=config.BATCH_SIZE)
        loss_M = train_model(model_3, train_loader_3, val_loader_3, config)
        
        delta = calculate_risk_reduction(loss_N, loss_M)
        
        log_d = f"{n},{delta:.6f}"
        print(f"Exp D: {log_d}")
        save_result_to_file("exp_d.txt", log_d)
        wandb.log({"Exp D: N": n, "Exp D: Delta": delta})

    wandb.finish()
    print("All experiments completed successfully.")

if __name__ == "__main__":
    run_experiment_suite()