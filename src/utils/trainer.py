import torch
import torch.optim as optim
import wandb
from tqdm import tqdm
from ..models.networks import ContrastiveLoss

def train_model(model, train_loader, val_loader, config):
    """
    Training loop with Early Stopping and WandB logging.
    
    Returns:
        best_val_loss (float)
    """
    criterion = ContrastiveLoss(margin=config.MARGIN)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    
    model.to(config.DEVICE)
    criterion.to(config.DEVICE)
    
    for epoch in range(config.MAX_EPOCHS):
        # --- Training Phase ---
        model.train()
        train_loss_total = 0
        for x1, x2, label in train_loader:
            x1, x2, label = x1.to(config.DEVICE), x2.to(config.DEVICE), label.to(config.DEVICE)
            optimizer.zero_grad()
            distance = model(x1, x2)
            loss = criterion(distance, label)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item()
            
        avg_train_loss = train_loss_total / len(train_loader)
        
        # --- Validation Phase ---
        model.eval()
        val_loss_total = 0
        with torch.no_grad():
            for x1, x2, label in val_loader:
                x1, x2, label = x1.to(config.DEVICE), x2.to(config.DEVICE), label.to(config.DEVICE)
                distance = model(x1, x2)
                loss = criterion(distance, label)
                val_loss_total += loss.item()
        
        avg_val_loss = val_loss_total / len(val_loader)
        
        # --- Logging ---
        wandb.log({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss
        })
        
        # --- Early Stopping Check ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= config.PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break
            
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    return best_val_loss