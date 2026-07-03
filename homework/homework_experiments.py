"""
Эксперименты с гиперпараметрами и Feature Engineering
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
import logging
from homework_model_modification import LinearRegressionWithRegularization, LogisticRegressionWithMetrics
from itertools import product
import os
from datetime import datetime

os.makedirs('logs', exist_ok=True)
os.makedirs('plots', exist_ok=True)
os.makedirs('results', exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/experiments_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def experiment_hyperparameters(X: torch.Tensor, y: torch.Tensor):
    """
    Эксперименты с гиперпараметрами: learning rates, batch sizes, optimizers
    """
    logger.info("="*60)
    logger.info("Hyperparameter Experiments")
    logger.info("="*60)
    
    results = []
    
    lrs = [0.001, 0.01, 0.1]
    batch_sizes = [16, 32, 64]
    optimizers = ['adam', 'sgd', 'rmsprop']
    
    logger.info(f"Testing {len(lrs)*len(batch_sizes)*len(optimizers)} combinations")
    logger.info(f"Learning rates: {lrs}")
    logger.info(f"Batch sizes: {batch_sizes}")
    logger.info(f"Optimizers: {optimizers}")
    
    X_np = X.numpy()
    y_np = y.numpy()
    X_train, X_val, y_train, y_val = train_test_split(
        X_np, y_np, test_size=0.2, random_state=42
    )
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)
    
    for lr, batch_size, opt_name in product(lrs, batch_sizes, optimizers):
        logger.info(f"\nTesting: lr={lr}, batch_size={batch_size}, optimizer={opt_name}")
        
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        model = nn.Linear(X.shape[1], 1)
        
        if opt_name == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=lr)
        elif opt_name == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=lr)
        else:
            optimizer = optim.RMSprop(model.parameters(), lr=lr)
        
        criterion = nn.MSELoss()
        
        train_losses = []
        val_losses = []
        for epoch in range(50):
            model.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
        
        results.append({
            'lr': lr,
            'batch_size': batch_size,
            'optimizer': opt_name,
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'train_losses': train_losses,
            'val_losses': val_losses
        })
        
        logger.info(f"  Final train loss: {train_losses[-1]:.4f}, val loss: {val_losses[-1]:.4f}")
    
    df_results = pd.DataFrame(results)
    df_results.to_csv('results/hyperparameter_experiments.csv', index=False)
    logger.info(f"\nResults saved to results/hyperparameter_experiments.csv")
    
    # Визуализация
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    ax1 = axes[0, 0]
    for result in results:
        if result['batch_size'] == 32 and result['optimizer'] == 'adam':
            ax1.plot(result['val_losses'], label=f"lr={result['lr']}")
    ax1.set_title('Effect of Learning Rate (batch_size=32, adam)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    for result in results:
        if result['lr'] == 0.01 and result['optimizer'] == 'adam':
            ax2.plot(result['val_losses'], label=f"batch={result['batch_size']}")
    ax2.set_title('Effect of Batch Size (lr=0.01, adam)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    for result in results:
        if result['lr'] == 0.01 and result['batch_size'] == 32:
            ax3.plot(result['val_losses'], label=result['optimizer'])
    ax3.set_title('Effect of Optimizer (lr=0.01, batch_size=32)')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Validation Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    pivot_data = df_results.pivot_table(
        values='final_val_loss',
        index='lr',
        columns=['batch_size', 'optimizer']
    )
    im = ax4.imshow(pivot_data.values, cmap='viridis_r')
    ax4.set_xticks(range(len(pivot_data.columns)))
    ax4.set_yticks(range(len(pivot_data.index)))
    ax4.set_xticklabels([str(col) for col in pivot_data.columns], rotation=45, ha='right')
    ax4.set_yticklabels([f"{idx:.3f}" for idx in pivot_data.index])
    ax4.set_title('Final Validation Loss Heatmap')
    plt.colorbar(im, ax=ax4)
    
    plt.tight_layout()
    plt.savefig('plots/hyperparameter_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Plots saved to plots/hyperparameter_results.png")
    
    best_result = min(results, key=lambda x: x['final_val_loss'])
    logger.info("\n" + "="*60)
    logger.info("Best Hyperparameters:")
    logger.info(f"  Learning rate: {best_result['lr']}")
    logger.info(f"  Batch size: {best_result['batch_size']}")
    logger.info(f"  Optimizer: {best_result['optimizer']}")
    logger.info(f"  Best validation loss: {best_result['final_val_loss']:.4f}")
    logger.info("="*60)
    
    with open('results/best_hyperparameters.txt', 'w') as f:
        f.write(f"Learning rate: {best_result['lr']}\n")
        f.write(f"Batch size: {best_result['batch_size']}\n")
        f.write(f"Optimizer: {best_result['optimizer']}\n")
        f.write(f"Best validation loss: {best_result['final_val_loss']:.4f}\n")
    
    return results


def feature_engineering_experiment(X: torch.Tensor, y: torch.Tensor):
    """
    Эксперименты с Feature Engineering
    """
    logger.info("\n" + "="*60)
    logger.info("Feature Engineering Experiments")
    logger.info("="*60)
    
    results = {}
    X_np = X.numpy()
    y_np = y.numpy()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_np, y_np, test_size=0.2, random_state=42
    )
    
    logger.info(f"Baseline: {X_train.shape[1]} features")
    
    # 1. Базовые признаки
    logger.info("\n1. Training baseline model...")
    results['baseline'] = train_and_evaluate(X_train, y_train, X_test, y_test)
    logger.info(f"   MSE: {results['baseline']['test_mse']:.4f}, R2: {results['baseline']['r2']:.4f}")
    
    # 2. Полиномиальные признаки
    logger.info("\n2. Training polynomial features model (degree=2)...")
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    logger.info(f"   Features: {X_train_poly.shape[1]} (increased from {X_train.shape[1]})")
    results['polynomial'] = train_and_evaluate(X_train_poly, y_train, X_test_poly, y_test)
    logger.info(f"   MSE: {results['polynomial']['test_mse']:.4f}, R2: {results['polynomial']['r2']:.4f}")
    
    # 3. Взаимодействия признаков
    logger.info("\n3. Training interaction features model...")
    interactions = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    X_train_inter = interactions.fit_transform(X_train)
    X_test_inter = interactions.transform(X_test)
    logger.info(f"   Features: {X_train_inter.shape[1]}")
    results['interactions'] = train_and_evaluate(X_train_inter, y_train, X_test_inter, y_test)
    logger.info(f"   MSE: {results['interactions']['test_mse']:.4f}, R2: {results['interactions']['r2']:.4f}")
    
    # 4. Статистические признаки
    logger.info("\n4. Training statistical features model...")
    X_train_stats = add_statistical_features(X_train)
    X_test_stats = add_statistical_features(X_test)
    logger.info(f"   Features: {X_train_stats.shape[1]} (added 5 statistical features)")
    results['statistical'] = train_and_evaluate(X_train_stats, y_train, X_test_stats, y_test)
    logger.info(f"   MSE: {results['statistical']['test_mse']:.4f}, R2: {results['statistical']['r2']:.4f}")
    
    # Визуализация
    plt.figure(figsize=(12, 6))
    names = list(results.keys())
    mse_scores = [results[name]['test_mse'] for name in names]
    r2_scores = [results[name]['r2'] for name in names]
    
    x = np.arange(len(names))
    width = 0.35
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    
    bars1 = ax1.bar(x - width/2, mse_scores, width, label='MSE', color='blue', alpha=0.7)
    bars2 = ax2.bar(x + width/2, r2_scores, width, label='R2 Score', color='green', alpha=0.7)
    
    ax1.set_xlabel('Feature Engineering Method', fontsize=12)
    ax1.set_ylabel('MSE (lower is better)', fontsize=12)
    ax2.set_ylabel('R2 Score (higher is better)', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha='right')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.title('Comparison of Feature Engineering Methods', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    for i, (mse, r2) in enumerate(zip(mse_scores, r2_scores)):
        ax1.text(i - width/2, mse, f'{mse:.2f}', ha='center', va='bottom', fontsize=9)
        ax2.text(i + width/2, r2, f'{r2:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('plots/feature_engineering_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Feature engineering comparison saved to plots/feature_engineering_comparison.png")
    
    results_df = pd.DataFrame(results).T
    results_df.to_csv('results/feature_engineering_results.csv')
    logger.info(f"Results saved to results/feature_engineering_results.csv")
    
    best_method = min(results, key=lambda x: results[x]['test_mse'])
    logger.info("\n" + "="*60)
    logger.info(f"Best Feature Engineering Method: {best_method}")
    logger.info(f"  MSE: {results[best_method]['test_mse']:.4f}")
    logger.info(f"  R2: {results[best_method]['r2']:.4f}")
    logger.info("="*60)
    
    return results


def train_and_evaluate(X_train: np.ndarray, y_train: np.ndarray, 
                       X_test: np.ndarray, y_test: np.ndarray,
                       epochs: int = 100) -> dict:
    """Вспомогательная функция для обучения и оценки модели"""
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)
    
    model = nn.Linear(X_train.shape[1], 1)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
    
    model.eval()
    with torch.no_grad():
        predictions = model(X_test)
        test_mse = criterion(predictions, y_test).item()
        y_test_np = y_test.numpy().flatten()
        pred_np = predictions.numpy().flatten()
        r2 = 1 - np.sum((y_test_np - pred_np)**2) / np.sum((y_test_np - np.mean(y_test_np))**2)
    
    return {'test_mse': test_mse, 'r2': r2, 'model': model}


def add_statistical_features(X: np.ndarray) -> np.ndarray:
    """Добавление статистических признаков"""
    stats = []
    for row in X:
        stats.append([
            np.mean(row),
            np.std(row),
            np.max(row) - np.min(row),
            np.median(row),
            np.sum(row)
        ])
    return np.hstack([X, np.array(stats)])


if __name__ == "__main__":
    logger.info("="*60)
    logger.info("California Housing - Experiments")
    logger.info("="*60)
    
    csv_path = 'california_housing_train.csv'
    if not os.path.exists(csv_path):
        logger.error(f"File {csv_path} not found!")
        exit(1)
    
    logger.info("Loading data...")
    df = pd.read_csv(csv_path)
    X = torch.tensor(df.drop('median_house_value', axis=1).values, dtype=torch.float32)
    y = torch.tensor(df['median_house_value'].values, dtype=torch.float32)
    
    logger.info(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    logger.info(f"Features: {list(df.drop('median_house_value', axis=1).columns)}")
    
    hyper_results = experiment_hyperparameters(X, y)
    feature_results = feature_engineering_experiment(X, y)
    
    logger.info("\n" + "="*60)
    logger.info("All experiments completed successfully!")
    logger.info("Results saved to:")
    logger.info("  - results/hyperparameter_experiments.csv")
    logger.info("  - results/feature_engineering_results.csv")
    logger.info("  - plots/hyperparameter_results.png")
    logger.info("  - plots/feature_engineering_comparison.png")
    logger.info("="*60)