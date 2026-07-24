# Задание 1: Модификация существующих моделей

from copy import deepcopy
import torch.nn as nn
import torch
from sklearn.metrics import (precision_score, recall_score, f1_score, 
  roc_auc_score, mean_absolute_percentage_error,
  r2_score, mean_absolute_error)
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# 1.1 Расширение линейной регрессии

class Early_stopping_train:
  def __init__(self, deadline_num_epochs_train):
    self.deadline_num_epochs_train = deadline_num_epochs_train
    self.current_epoch = 0
    self.best_loss = None

  def try_save_best_loss(self, loss):
    if self.best_loss is None or loss < self.best_loss:
      self.best_loss = loss
      self.current_epoch = 0
      return True
    else:
      self.current_epoch += 1
      print('+++++++++++++++++++++++++++++++++')
      print(f"Early Stopping: {self.current_epoch} / {self.deadline_num_epochs_train} эпох без улучшений. (Лучший лосс: {self.best_loss}, Текущий лосс: {loss})")
      print('+++++++++++++++++++++++++++++++++')
      return False

  def isStopped(self):
    return self.current_epoch >= self.deadline_num_epochs_train

class linearRegres(nn.Module):
  def __init__(self, input_dim, L1=0, L2=0, deadline_num_epochs_train=None):
    super().__init__()
    self.linear = nn.Linear(input_dim, 1)
    self.criterion = nn.MSELoss()
    self.L1 = L1
    self.L2 = L2
    self.early_stopping = None if deadline_num_epochs_train is None else Early_stopping_train(deadline_num_epochs_train)
    self.best_weights = None

  def forward(self, x):
    out = self.linear(x)
    return out

  def save_best_weights(self, loss, is_test=False):
    if self.early_stopping and is_test and self.early_stopping.try_save_best_loss(loss):
      self.best_weights = deepcopy(self.state_dict())

# 1.2 Расширение логистической регрессии

class MultiLogisticLinearRegres(nn.Module):
  def __init__(self, input_dim, num_classes, names_classes):
    super().__init__()
    self.linear = nn.Linear(input_dim, num_classes)
    self.num_classes = num_classes
    self.names_classes = names_classes
    self.input_dim = input_dim
    self.criterion = nn.CrossEntropyLoss()

  def predict(self, x, device='cpu'):
    self.eval()
    with torch.no_grad():
      x = x.to(device)
      out = self(x)
    return torch.argmax(out, dim=1)

  def forward(self, x):
    out = self.linear(x)
    return out

  # реализация метрик
  @staticmethod
  def get_dict_metrics_regres(all_target, all_pred):
    all_target = np.array(all_target)
    all_pred = np.array(all_pred)

    mae = mean_absolute_error(all_target, all_pred)
    mae_per = mean_absolute_percentage_error(all_target, all_pred)
    return {
      'mae': mae,
      'mae_per': mae_per,
    }

  # confusion matrix

  def _get_true_and_pred_target(self, dataloader, device):
    y_true, y_pred = [], []
    for batch_x, batch_y in tqdm(dataloader, desc='Получение y_true и y_pred'):
      pred_batch = self.predict(batch_x, device)
      y_pred.append(pred_batch)
      y_true.append(batch_y.to(device))
    y_true = torch.cat(y_true)
    y_pred = torch.cat(y_pred)
    return y_true, y_pred

  def _get_confusion_matrix(self, dataloader, num_classes, device):
    y_true, y_pred = self._get_true_and_pred_target(dataloader, device)
    flat_indiced = y_true * num_classes + y_pred
    confusion_matrix = torch.bincount(flat_indiced.long(), minlength=int(num_classes ** 2)).reshape(num_classes, num_classes)
    return confusion_matrix

  def plot_confusion_matrix(self, dataloader, names_classes, target_name, device):
    confusion_matrix = self._get_confusion_matrix(dataloader, len(names_classes), device)
    plt.figure(figsize=(6, 4))
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=names_classes, yticklabels=names_classes)
    plt.title(f'Confusion Matrix — target: {target_name}', pad=15, fontsize=12, fontweight='bold')
    plt.ylabel('Истинные классы', fontsize=11)
    plt.xlabel('Предсказанные классы моделью', fontsize=11)
    plt.show()









