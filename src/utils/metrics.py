import torch
from .trainer import train_model

def calculate_test_loss(model, test_loader, config):
    """
    Evaluates the model on the test set.
    """
    from ..models.networks import ContrastiveLoss
    
    criterion = ContrastiveLoss(margin=config.MARGIN)
    model.to(config.DEVICE)
    model.eval()
    
    total_loss = 0
    with torch.no_grad():
        for x1, x2, label in test_loader:
            x1, x2, label = x1.to(config.DEVICE), x2.to(config.DEVICE), label.to(config.DEVICE)
            distance = model(x1, x2)
            loss = criterion(distance, label)
            total_loss += loss.item()
            
    return total_loss / len(test_loader)

def calculate_risk_reduction(loss_N, loss_M):
    """
    Calculates Delta = Loss_N - Loss_M.
    """
    return loss_N - loss_M