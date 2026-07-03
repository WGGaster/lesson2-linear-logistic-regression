"""
Модификация линейной и логистической регрессии
Добавление регуляризации, early stopping, многоклассовой классификации и метрик
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
from datetime import datetime

# Настройка логирования
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class LinearRegressionWithRegularization(nn.Module):
    """
    Линейная регрессия с L1 и L2 регуляризацией и early stopping
    """
    def __init__(self, input_dim: int, l1_lambda: float = 0.0, l2_lambda: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda
        
    def forward(self, x):
        return self.linear(x)
    
    def regularization_loss(self):
        l1_loss = 0
        l2_loss = 0
        for param in self.parameters():
            l1_loss += torch.sum(torch.abs(param))
            l2_loss += torch.sum(param ** 2)
        return self.l1_lambda * l1_loss + self.l2_lambda * l2_loss


class LogisticRegressionWithMetrics(nn.Module):
    """
    Логистическая регрессия с поддержкой многоклассовой классификации
    """
    def __init__(self, input_dim: int, n_classes: int = 2, l2_lambda: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(input_dim, n_classes)
        self.n_classes = n_classes
        self.l2_lambda = l2_lambda
        
    def forward(self, x):
        return self.linear(x)
    
    def regularization_loss(self):
        return self.l2_lambda * sum(torch.sum(param ** 2) for param in self.parameters())


def train_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    epochs: int = 100,
    patience: int = 10,
    device: str = 'cpu',
    is_classification: bool = False,
    model_name: str = 'model'
):
    """
    Обучение модели с early stopping
    """
    logger.info(f"Starting training for {epochs} epochs with patience={patience}")
    logger.info(f"Device: {device}, Classification: {is_classification}")
    
    model.to(device)
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    train_losses = []
    val_losses = []
    
    os.makedirs('models', exist_ok=True)
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            
            if is_classification and len(batch_y.shape) == 1:
                batch_y = batch_y.long()
            
            loss = criterion(outputs, batch_y)
            
            if hasattr(model, 'regularization_loss'):
                loss += model.regularization_loss()
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                
                if is_classification and len(batch_y.shape) == 1:
                    batch_y = batch_y.long()
                
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        if epoch % 10 == 0 or epoch == epochs - 1:
            logger.info(f'Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, f'models/{model_name}_best.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f'Early stopping at epoch {epoch+1}')
                break
    
    if best_model_state:
        model.load_state_dict(best_model_state)
        logger.info(f'Loaded best model with val_loss={best_val_loss:.4f}')
    
    logger.info(f"Training completed. Best val loss: {best_val_loss:.4f}")
    
    return {
        'model': model,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss
    }


def calculate_classification_metrics(model: nn.Module, test_loader: DataLoader, device: str = 'cpu'):
    """
    Расчет метрик классификации: precision, recall, F1, ROC-AUC
    """
    logger.info("Calculating classification metrics...")
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            
            if model.n_classes == 2:
                probs = torch.sigmoid(outputs).cpu().numpy()
                preds = (probs > 0.5).astype(int)
                all_probs.extend(probs[:, 0])
            else:
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                all_probs.extend(probs)
            
            all_preds.extend(preds.flatten())
            all_labels.extend(batch_y.cpu().numpy().flatten())
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    metrics = {
        'precision': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
        'recall': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
        'f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    }
    
    if model.n_classes == 2:
        try:
            metrics['roc_auc'] = roc_auc_score(all_labels, all_probs)
        except:
            metrics['roc_auc'] = 0.5
    
    logger.info(f"Classification metrics: {metrics}")
    return metrics, all_labels, all_preds


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray, n_classes: int = 2):
    """Визуализация матрицы ошибок"""
    os.makedirs('plots', exist_ok=True)
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('plots/confusion_matrix.png', dpi=100, bbox_inches='tight')
    plt.show()
    logger.info("Confusion matrix saved to plots/confusion_matrix.png")


def plot_training_history(train_losses: list, val_losses: list):
    """Визуализация истории обучения"""
    os.makedirs('plots', exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training History with Early Stopping')
    plt.grid(True, alpha=0.3)
    plt.savefig('plots/training_history.png', dpi=100, bbox_inches='tight')
    plt.show()
    logger.info("Training history saved to plots/training_history.png")


if __name__ == "__main__":
    logger.info("="*50)
    logger.info("Starting Model Modification Demo")
    logger.info("="*50)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Генерируем синтетические данные
    logger.info("Generating synthetic data...")
    X = torch.randn(1000, 5)
    y = torch.randn(1000, 1)
    
    train_data = TensorDataset(X[:800], y[:800])
    val_data = TensorDataset(X[800:900], y[800:900])
    
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32)
    
    # Модель с регуляризацией
    logger.info("\n--- Linear Regression with Regularization ---")
    model = LinearRegressionWithRegularization(5, l1_lambda=0.01, l2_lambda=0.01)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    result = train_with_early_stopping(
        model, train_loader, val_loader, criterion, optimizer,
        epochs=100, patience=5, device=device, model_name='linear_regression'
    )
    
    plot_training_history(result['train_losses'], result['val_losses'])
    
    logger.info("="*50)
    logger.info("Demo completed successfully!")
    logger.info("="*50)