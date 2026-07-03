"""
Кастомный Dataset для CSV файлов и эксперименты с датасетами
"""

import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from homework_model_modification import LinearRegressionWithRegularization, LogisticRegressionWithMetrics
import logging
import os
from datetime import datetime

os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/datasets_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class CustomCSVDataset(Dataset):
    """
    Кастомный Dataset для работы с CSV файлами
    Поддерживает различные типы данных: числовые, категориальные, бинарные
    """
    def __init__(
        self,
        csv_path: str,
        target_column: str,
        categorical_columns: list = None,
        normalize: bool = True,
        test_size: float = 0.2
    ):
        logger.info(f"Initializing dataset from {csv_path}")
        self.data = pd.read_csv(csv_path)
        self.target_column = target_column
        self.categorical_columns = categorical_columns or []
        
        logger.info(f"Loaded {len(self.data)} rows, {len(self.data.columns)} columns")
        
        self._preprocess_data()
        
        X = self.data.drop(columns=[target_column])
        y = self.data[target_column]
        
        logger.info(f"Features: {list(X.columns)}")
        logger.info(f"Target: {target_column}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        self.scaler = StandardScaler() if normalize else None
        if self.scaler:
            numeric_columns = X.select_dtypes(include=[np.number]).columns
            X_train[numeric_columns] = self.scaler.fit_transform(X_train[numeric_columns])
            X_test[numeric_columns] = self.scaler.transform(X_test[numeric_columns])
            logger.info(f"Normalized {len(numeric_columns)} numeric columns")
        
        self.X_train = torch.tensor(X_train.values, dtype=torch.float32)
        self.y_train = torch.tensor(y_train.values, dtype=torch.float32).reshape(-1, 1)
        self.X_test = torch.tensor(X_test.values, dtype=torch.float32)
        self.y_test = torch.tensor(y_test.values, dtype=torch.float32).reshape(-1, 1)
        
        logger.info(f"Dataset ready: {self.X_train.shape[0]} train, {self.X_test.shape[0]} test samples")
    
    def _preprocess_data(self):
        initial_len = len(self.data)
        self.data = self.data.dropna()
        if len(self.data) < initial_len:
            logger.warning(f"Dropped {initial_len - len(self.data)} rows with missing values")
        
        for col in self.categorical_columns:
            if col in self.data.columns:
                le = LabelEncoder()
                self.data[col] = le.fit_transform(self.data[col].astype(str))
                logger.info(f"Encoded categorical column: {col}")
        
        for col in self.data.columns:
            if self.data[col].nunique() == 2 and col != self.target_column:
                self.data[col] = self.data[col].astype(int)
    
    def get_train_data(self):
        return self.X_train, self.y_train
    
    def get_test_data(self):
        return self.X_test, self.y_test
    
    def get_feature_names(self):
        return self.data.drop(columns=[self.target_column]).columns.tolist()


def train_and_evaluate_regression(dataset: CustomCSVDataset):
    """
    Обучение линейной регрессии на датасете
    """
    from homework_model_modification import LinearRegressionWithRegularization, train_with_early_stopping, plot_training_history
    import torch.nn as nn
    import torch.optim as optim
    
    logger.info("="*60)
    logger.info("Training Regression Model")
    logger.info("="*60)
    
    X_train, y_train = dataset.get_train_data()
    X_test, y_test = dataset.get_test_data()
    
    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Test data shape: {X_test.shape}")
    
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    input_dim = X_train.shape[1]
    model = LinearRegressionWithRegularization(input_dim, l2_lambda=0.01)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    logger.info(f"Model input dimension: {input_dim}")
    
    result = train_with_early_stopping(
        model, train_loader, test_loader, criterion, optimizer,
        epochs=100, patience=10, model_name='regression_model'
    )
    
    plot_training_history(result['train_losses'], result['val_losses'])
    
    model.eval()
    with torch.no_grad():
        predictions = model(X_test)
        mse = criterion(predictions, y_test)
        rmse = torch.sqrt(mse)
        
        y_mean = y_test.mean()
        ss_tot = torch.sum((y_test - y_mean) ** 2)
        ss_res = torch.sum((y_test - predictions) ** 2)
        r2 = 1 - ss_res / ss_tot
        
        logger.info("="*60)
        logger.info("Test Results:")
        logger.info(f"  MSE: {mse.item():.4f}")
        logger.info(f"  RMSE: {rmse.item():.4f}")
        logger.info(f"  R2 Score: {r2.item():.4f}")
        logger.info("="*60)
    
    os.makedirs('results', exist_ok=True)
    with open('results/regression_results.txt', 'w') as f:
        f.write(f"MSE: {mse.item():.4f}\n")
        f.write(f"RMSE: {rmse.item():.4f}\n")
        f.write(f"R2 Score: {r2.item():.4f}\n")
    
    return model, result


if __name__ == "__main__":
    logger.info("="*60)
    logger.info("California Housing Dataset Analysis")
    logger.info("="*60)
    
    csv_path = 'california_housing_train.csv'
    if not os.path.exists(csv_path):
        logger.error(f"File {csv_path} not found!")
        exit(1)
    
    dataset = CustomCSVDataset(
        csv_path,
        target_column='median_house_value',
        normalize=True
    )
    
    X_train, y_train = dataset.get_train_data()
    logger.info("\nDataset Statistics:")
    logger.info(f"  Train samples: {X_train.shape[0]}")
    logger.info(f"  Features: {X_train.shape[1]}")
    logger.info(f"  Target mean: {y_train.mean().item():.2f}")
    logger.info(f"  Target std: {y_train.std().item():.2f}")
    logger.info(f"  Target min: {y_train.min().item():.2f}")
    logger.info(f"  Target max: {y_train.max().item():.2f}")
    
    model, result = train_and_evaluate_regression(dataset)
    
    logger.info("\n" + "="*60)
    logger.info("Analysis completed successfully!")
    logger.info("="*60)