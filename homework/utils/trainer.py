from sklearn.metrics import (precision_score, recall_score, f1_score, 
  roc_auc_score, mean_absolute_percentage_error,
  r2_score, mean_absolute_error)
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from contextlib import nullcontext
import torch.optim as optim
import torch.nn as nn
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



def run_epoch_linear_regres(model: nn.Module, loader: DataLoader, epoch: int, isTest: bool = False, device='cpu', optimizer=None):
  total_loss = 0
  context = torch.no_grad() if isTest else nullcontext()
  with context:
    for i, (batch_x, batch_y) in enumerate(tqdm(loader)):
      x, y = batch_x.to(device), batch_y.to(device)
      if not isTest and optimizer is not None:
        optimizer.zero_grad()
      out = model(x)
      loss  = model.criterion(out, y.unsqueeze(1))
      model_params = list(model.parameters())
      l1 = model.L1 * sum([torch.abs(x).sum() for x in model_params])
      l2 = model.L2 * sum([(x ** 2).sum() for x in model_params])
      loss += l1 + l2
      if not isTest and optimizer is not None:
        loss.backward()
        optimizer.step()
      total_loss += loss.item()
  avg_loss = total_loss / (i + 1)
  model.save_best_weights(avg_loss, isTest)
  return avg_loss

def get_dict_metrics_classif(all_preds, all_probs, all_targets):
  all_targets = np.array(all_targets)
  all_probs  = np.array(all_probs)
  unique_classes = np.unique(all_targets)
  prec = precision_score(all_targets, all_preds, average='macro')
  rec = recall_score(all_targets, all_preds, average='macro')
  f1 = f1_score(all_targets, all_preds, average='macro')
  roc_auc = 0
  if len(unique_classes) > 2:
    roc_auc = roc_auc_score(all_targets, all_probs, multi_class='ovr', average='macro')
  elif len(unique_classes) == 2:
    roc_auc = roc_auc_score(all_targets, all_probs[:, 1])
  return {
    'precision': prec,
    'recall': rec,
    'F1-score': f1,
    'ROC-AUC': roc_auc
  }

def run_epoch_classif(model: nn.Module, loader: DataLoader, epoch: int, isTest: bool = False, device='cpu', optimizer=None):
  total_loss = 0
  context = torch.no_grad() if isTest else nullcontext()
  all_preds, all_probs, all_targets = [], [], []
  with context:
    for i, (batch_x, batch_y) in enumerate(tqdm(loader)):
      x, y = batch_x.to(device), batch_y.to(device)

      if not isTest and optimizer is not None:
        optimizer.zero_grad()
      out = model(x)
      loss  = model.criterion(out, y.long())
      if not isTest and optimizer is not None:
        loss.backward()
        optimizer.step()
      total_loss += loss.item()

      preds  = torch.argmax(out, dim=1).cpu().numpy()
      probs  = torch.softmax(out, dim=1).cpu().detach().numpy()
      targets = y.cpu().numpy()

      all_preds.extend(preds)
      all_probs.extend(probs)
      all_targets.extend(targets)


  avg_loss = total_loss / (i + 1)
  statistic = get_dict_metrics_classif(all_preds, all_probs, all_targets)
  return avg_loss, statistic


def train_linear_regres(model, trainloader, testloader, device, epochs=5, optim_name="Adam", lr=0.1):
  optimizer = get_optimizer(model, optim_name, lr)
  train_totals_loss, test_totals_loss = [], []
  for epoch in range(epochs):
    print(f'Эпоха {epoch + 1}/{epochs}:')
    print('Тренировка...')
    avg_loss = run_epoch_linear_regres(model, trainloader, epoch=epoch, device=device, optimizer=optimizer)
    train_totals_loss.append(avg_loss)
    print('Тестирование...')
    avg_loss = run_epoch_linear_regres(model, testloader, epoch=epoch, isTest=True, device=device)
    test_totals_loss.append(avg_loss)
    print()
    print(f'loss-train = {train_totals_loss[-1]}, test-loss = {test_totals_loss[-1]}')
    if model.early_stopping is not None and model.early_stopping.isStopped():
      model.load_state_dict(model.best_weights)
      print('+++++++++++++++++++++++++++++++++')
      print("Сработала рання остановка!")
      break
    print('--------------------')
  print('==============================')
  return {
      'train_avg_loss': train_totals_loss,
      'test_avg_loss': test_totals_loss
  }

def get_optimizer(model, optim_name, lr):
  if optim_name == "Adam":
    return optim.Adam(model.parameters(), lr=lr)
  elif optim_name == 'SGD':
    return optim.SGD(model.parameters(), lr=lr)
  return optim.RMSprop(model.parameters(), lr=lr)

def train_classif(model, trainloader, testloader, device, epochs=5, optim_name="Adam", lr=0.1):
  optimizer = get_optimizer(model, optim_name, lr)
  train_totals_loss, test_totals_loss = [], []
  train_accuracy_statistics, test_accuracy_statistics = [], []
  for epoch in range(epochs):
    print(f'Эпоха {epoch + 1}/{epochs}:')
    print('Тренировка...')
    avg_loss, statistic = run_epoch_classif(model, trainloader, epoch=epoch, device=device, optimizer=optimizer)
    train_totals_loss.append(avg_loss)
    train_accuracy_statistics.append(statistic)
    print('Тестирование...')
    avg_loss, statistic = run_epoch_classif(model, testloader, epoch=epoch, isTest=True, device=device)
    test_totals_loss.append(avg_loss)
    test_accuracy_statistics.append(statistic)
    print()
    print(f'loss-train = {train_totals_loss[-1]}, test-loss = {test_totals_loss[-1]}')
    print('train-accuracy:')
    for accuracy in train_accuracy_statistics[-1]:
      print(f'{accuracy} =  {train_accuracy_statistics[-1][accuracy]}')
    print('test-accuracy:')
    for accuracy in test_accuracy_statistics[-1]:
      print(f'{accuracy} =  {test_accuracy_statistics[-1][accuracy]}')
    print('--------------------')
  return {
      'train_avg_loss': train_totals_loss,
      'test_avg_loss': test_totals_loss,
      'train_accuracy_statistics': train_accuracy_statistics,
      'test_accuracy_statistics': test_accuracy_statistics
  }




