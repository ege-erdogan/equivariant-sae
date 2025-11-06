import matplotlib.pyplot as plt
from torch.linalg import matrix_power as matpow
import numpy as np
import scipy.stats
from typing import List, Optional, Callable, Dict
from sae import SAE
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity as csim


def plot_losses(history: Dict[str, List], show: bool = True):
    loss_names = list(history.keys())
    n_plots = len(loss_names)

    fig = plt.figure(figsize=(4 * n_plots, 4))
    for idx, key in enumerate(loss_names):
        plt.subplot(1, n_plots, idx + 1)
        plt.plot(history[key])
        plt.title(key)
        plt.yscale("log")
        plt.grid(alpha=0.5)
        plt.xlabel("Epoch")
        plt.ylabel(key)
    plt.tight_layout()
    if show:
        plt.show()
    else:
        return fig
