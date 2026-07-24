from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np


def get_train_and_test_loaders(dataset, len_train, batch_size=32):
  len_test = len(dataset) - len_train

  train_dataset, test_dataset = random_split(dataset, [len_train, len_test])

  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
  return train_loader, test_loader

def plot_training_history_loss(history):
    plt.figure(figsize=(6, 3))
    n_epochs = len(history['train_avg_loss'])
    x_vals = np.arange(1, n_epochs + 1)
    plt.plot(x_vals, history['train_avg_loss'], label='Train Loss')
    plt.plot(x_vals, history['test_avg_loss'], label='Test Loss')
    plt.title('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_training_history_accuracy(history, 
  list_metrics=['precision', 'recall', 'F1-score', 'ROC-AUC']):
    n_metrics = len(list_metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 4))

    if n_metrics == 1:
        axes = [axes]

    n_epochs = len(history['train_accuracy_statistics'])
    x_vals = np.arange(1, n_epochs + 1)

    for ax, metric in zip(axes, list_metrics):
        train_vals = [acc[metric] for acc in history['train_accuracy_statistics']]
        test_vals  = [acc[metric] for acc in history['test_accuracy_statistics']]

        ax.plot(x_vals, train_vals, label=f'Train {metric}')
        ax.plot(x_vals, test_vals,  label=f'Test {metric}')
        ax.set_title(f'Accuracy: {metric}')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.show()

  
def plot_histories_loss(histories: dict[str, dict[str, list]], title):
  n_epochs = len(list(histories.values())[0]['train_avg_loss'])
  x_vals = np.arange(1, n_epochs + 1)
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
  for key, value in histories.items():
    ax1.plot(x_vals, value['train_avg_loss'], label=key)
    ax2.plot(x_vals, value['test_avg_loss'], label=key)
  for ax in (ax1, ax2):
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_xticks(np.arange(1, n_epochs + 1, 1))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('loss')

  ax1.set_title('Train')
  ax2.set_title('Test')
  plt.suptitle(title)
  plt.tight_layout()
  plt.close(fig)
  return fig

def plot_training_histories_accuracy(histories: dict[str, dict[str, list]], title,
  list_metrics=['precision', 'recall', 'F1-score', 'ROC-AUC']):
    name_rows = ['train_accuracy_statistics', 'test_accuracy_statistics']
    n_metrics = len(list_metrics)
    fig, axes = plt.subplots(2, n_metrics, figsize=(4 * n_metrics, 8))
    n_epochs = len(list(histories.values())[0]['train_avg_loss'])
    x_vals = np.arange(1, n_epochs + 1)
    for key, value in histories.items():
      for i in range(2):
        for j in range(n_metrics):
          vals = [acc[list_metrics[j]] for acc in value[name_rows[i]]]
          axes[i, j].plot(x_vals, vals, label=key)

    for i in range(2):
        for j in range(n_metrics):
            ax = axes[i, j]
            ax.legend()
            ax.set_xticks(np.arange(1, n_epochs + 1, 1))
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_xlabel('Epoch')

            if i == 0:
                ax.set_title(f'Train {list_metrics[j]}')
            else:
                ax.set_title(f'Test {list_metrics[j]}')
    plt.suptitle(title)
    plt.tight_layout()
    plt.close(fig)
    return fig





