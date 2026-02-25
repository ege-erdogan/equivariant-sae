import random
import io
import pandas as pd
from tqdm import tqdm
import wandb
from typing import Any, Dict, List, Tuple, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import pickle
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST
from huggingface_hub import hf_hub_download
from omegaconf import DictConfig
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader as pyg_dataloader
from scipy.optimize import linear_sum_assignment
from galaxy_datasets.pytorch import GZ2
from galaxy_datasets import galaxy_mnist
from torch.linalg import matrix_power as matpow
from overcomplete.sae import RATopKSAE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import warnings

from scipy.stats import kendalltau

@torch.no_grad()
def compute_probe_metrics(latents, firings, k=1):
    """
    Train logistic probes to predict each ground truth feature from top-k SAE latents.

    Args:
        latents: [n_data, sae_latent_dim] SAE latent activations
        firings: [n_data, n_features] ground truth binary feature firings
        k: number of top latents to use for each probe

    Returns:
        dict with mean F1 score across all features
    """
    warnings.filterwarnings("ignore")
    latents_np = latents.cpu().numpy()
    firings_np = firings.cpu().numpy()

    n_features = firings_np.shape[1]
    diag_f1_scores, f1_scores = [], []

    for i in range(n_features):
        y = firings_np[:, i] 

        if len(np.unique(y)) < 2:
            continue

        pos_mask = y == 1
        neg_mask = y == 0

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue

        pos_mean = latents_np[pos_mask].mean(axis=0)
        neg_mean = latents_np[neg_mask].mean(axis=0)
        mean_diff = np.abs(pos_mean - neg_mean)

        top_k_indices = np.argsort(mean_diff)[-k:]
        X = latents_np[:, top_k_indices] + 1e-8

        probe = LogisticRegression(max_iter=1000, random_state=42)
        probe.fit(X, y)

        all_f1_scores = []
        for j in range(n_features):
            y_target = firings_np[:, j]
            y_pred = probe.predict(X)
            f1 = f1_score(y_pred, y_target)
            all_f1_scores.append(f1)
            if i == j:
                diag_f1_scores.append(f1)

        f1_scores.append(all_f1_scores)

    mean_same_feature_f1 = np.mean(diag_f1_scores)

    return {
        f"probe_top{k}_mean_f1": mean_same_feature_f1,
        f"probe_top{k}_all_f1": np.array(f1_scores),
        f"probe_top{k}_n_features": len(f1_scores),
    }


@torch.no_grad()
def eval_test_recons(sae, experiment, testloader, batch_size, orbit_size, device, transform_output=False):
    err = 0
    l1_sum = 0
    l0_sum = 0

    latentss, firingss = [], []
    for i, x in enumerate(testloader):
        firings = experiment.test_firings[
            i * batch_size : (i + 1) * batch_size
        ]
        x = x[0].to(device)
        for k in range(orbit_size):
            x = x @ matpow(experiment.M, k)
            if isinstance(sae, RATopKSAE):
                _, latents, x_hat = sae.forward(x)
            else:
                x_hat, latents = sae.forward(x)
            if transform_output:
                x_hat = x_hat @ matpow(experiment.M, k)
            err += F.mse_loss(x, x_hat).item()
            l1_sum += latents.abs().mean().item()
            l0_sum += (latents != 0).float().mean().item()
            latentss.append(latents)
            firingss.append(firings)

    latents = torch.cat(latentss).to(device)
    firings = torch.cat(firingss).to(device)
    # Compute probe metrics
    probe_top1_metrics = compute_probe_metrics(latents, firings, k=1)
    probe_top4_metrics = compute_probe_metrics(latents, firings, k=4)

    n_total = len(testloader) * orbit_size
    return {
        "mse": err / n_total,
        "l1": l1_sum / n_total,
        "l0": l0_sum / n_total,
        **probe_top1_metrics,
        **probe_top4_metrics,
    }


def latent_rank_correlation(
    firings: torch.Tensor, min_avg_activation: float = 0.1, top_k: int = 20
) -> torch.Tensor:
    """
    Args:
        firings: (|G|, n_samples, n_latents) activations per orientation
        min_avg_activation: minimum average activation to include a latent (else NaN)
        top_k: number of top activating examples to use for rank correlation
    Returns:
        (n_latents,) average Spearman correlation per latent across non-identity orientations
    """
    n_groups, n_samples, n_latents = firings.shape

    # Filter by average activation across all orientations and samples
    avg_activation = firings.mean(dim=(0, 1))  # (n_latents,)
    alive = avg_activation >= min_avg_activation

    correlations = torch.zeros(n_latents)

    for j in range(n_latents):
        if not alive[j]:
            correlations[j] = float("nan")
            continue

        # Get top-k indices from canonical orientation (orientation 0)
        canonical_acts = firings[0, :, j]
        k = min(top_k, n_samples)
        topk_indices = canonical_acts.topk(k).indices  # (k,)

        # Get activations for these samples across all orientations
        canonical_ranks = canonical_acts[topk_indices].numpy()

        scores = []
        for p in range(1, n_groups):
            transformed_ranks = firings[p, topk_indices, j].numpy()
            # Spearman correlation between canonical and transformed rankings
            # corr, _ = spearmanr(canonical_ranks, transformed_ranks)
            corr, _ = kendalltau(canonical_ranks, transformed_ranks)

            if not np.isnan(corr):
                scores.append(corr)

        correlations[j] = np.mean(scores) if scores else float("nan")

    return correlations


class GalaxyMNISTDataset(Dataset):
    def __init__(self, catalog, transform=None):
        self.file_locs = catalog["file_loc"].tolist()
        self.labels = catalog["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.file_locs)

    def __getitem__(self, idx):
        from PIL import Image

        with Image.open(self.file_locs[idx]) as img:
            img = img.copy()  # Force load into memory and close file handle
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label


def load_galaxy_mnist(batch_size: int, root: str = "./data", seed: int = 42):
    catalog, _ = galaxy_mnist(root=root, download=True, train=True)
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = GalaxyMNISTDataset(catalog, transform=transform)

    torch.manual_seed(seed)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size]
    )

    trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=batch_size)

    aug_train_dataset = RotationAugmentedGZ2Dataset(train_dataset)
    aug_test_dataset = RotationAugmentedGZ2Dataset(test_dataset)
    aug_trainloader = DataLoader(aug_train_dataset, batch_size=batch_size, shuffle=True)
    aug_testloader = DataLoader(aug_test_dataset, batch_size=batch_size)

    return trainloader, testloader, aug_trainloader, aug_testloader


def tensorize_dataloader(dataloader: DataLoader, shuffle: bool = None) -> DataLoader:
    """Convert a dataloader to a tensor-backed dataloader for faster iteration.

    Args:
        dataloader: The original dataloader to convert
        shuffle: Whether to shuffle. If None, uses the original dataloader's shuffle setting.
    """
    images, labels = [], []
    for img, lbl in tqdm(dataloader, desc="Tensorizing dataloader"):
        images.append(img)
        labels.append(lbl)
    images = torch.cat(images)
    labels = torch.cat(labels)

    dataset = torch.utils.data.TensorDataset(images, labels)
    if shuffle is None:
        shuffle = isinstance(dataloader.sampler, torch.utils.data.sampler.RandomSampler)
    return DataLoader(dataset, batch_size=dataloader.batch_size, shuffle=shuffle)


class HFImageDataset(Dataset):
    def __init__(self, hf_dataset, transform):
        self.hf_dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        img = item["image"]
        print(item.keys())
        assert False
        img_id = item["id_str"]

        try:
            # Convert PIL image to RGB if needed
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_tensor = self.transform(img)
            return img_tensor, img_id
        except Exception as e:
            print(f"Error processing image {img_id}: {e}")
            # Return a zero tensor with the correct shape if image processing fails
            return torch.zeros(3, 224, 224), img_id


class RotationAugmentedGZ2Dataset(Dataset):
    """Wraps a dataset to return 4x samples with 90-degree rotations."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.angles = [0, 90, 180, 270]

    def __len__(self):
        return len(self.dataset) * 4

    def __getitem__(self, idx):
        orig_idx = idx // 4
        angle_idx = idx % 4
        img, label = self.dataset[orig_idx]
        rotated = transforms.functional.rotate(img, self.angles[angle_idx])
        return rotated, label


def load_gz2(batch_size: int, base_path: str, n_samples: int = -1):
    # dataset = GZ2(root=base_path, train=True, download=False)
    dataset = galaxy_mnist(root=base_path, train=True, download=False)

    image_size = 224

    transform = transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    )

    train_dataset = HFImageDataset(dataset, transform=transform)

    if n_samples != -1:
        train_dataset = torch.utils.data.Subset(
            train_dataset, range(min(n_samples, len(train_dataset)))
        )

    train_size = int(0.8 * len(train_dataset))
    test_size = len(train_dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, test_size]
    )

    trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=batch_size)

    aug_train_dataset = RotationAugmentedGZ2Dataset(train_dataset)
    aug_test_dataset = RotationAugmentedGZ2Dataset(test_dataset)
    aug_trainloader = DataLoader(aug_train_dataset, batch_size=batch_size, shuffle=True)
    aug_testloader = DataLoader(aug_test_dataset, batch_size=batch_size)

    return trainloader, testloader, aug_trainloader, aug_testloader


def galaxy_imshow_tensor(im):
    plt.subplot(1, 4, 1)
    plt.imshow(im[0], cmap="gray")
    plt.axis("off")
    plt.title("g")
    plt.subplot(1, 4, 2)
    plt.imshow(im[1], cmap="gray")
    plt.axis("off")
    plt.title("r")
    plt.subplot(1, 4, 3)
    plt.imshow(im[2], cmap="gray")
    plt.axis("off")
    plt.title("i")
    plt.subplot(1, 4, 4)
    plt.imshow(im[3], cmap="gray")
    plt.axis("off")
    plt.title("z")
    plt.show()


# Define random rotation augmentation
def random_rotation(data):
    """Apply random 3D rotation to molecular coordinates"""
    # Generate random rotation matrix using QR decomposition
    H = torch.randn(3, 3)
    Q, R = torch.linalg.qr(H)
    # Ensure proper rotation (det = 1)
    Q = Q @ torch.diag(torch.sign(torch.diag(R)))

    # Rotate positions
    data.pos = data.pos @ Q.T

    return data


def discrete_rotation(data, axis="xyz", k=None):
    """Apply random discrete 3D rotation to each molecule in a batch independently.
    Each molecule's axes are rotated by a random choice of 0, 90, 180, or 270 degrees.
    """
    device = data.pos.device
    rotated_data = data.clone()
    angles = [0, 90, 180, 270]

    # Get the number of molecules in the batch
    num_molecules = data.batch.max().item() + 1

    # Rotate each molecule independently
    for mol_idx in range(num_molecules):
        # Get mask for this molecule
        mask = data.batch == mol_idx

        # Randomly choose angles for this molecule
        if k is None:
            angle_x = random.choice(angles) if "x" in axis else 0
            angle_y = random.choice(angles) if "y" in axis else 0
            angle_z = random.choice(angles) if "z" in axis else 0
        else:
            angle_x = k * 90 if "x" in axis else 0
            angle_y = k * 90 if "y" in axis else 0
            angle_z = k * 90 if "z" in axis else 0

        # Convert to radians
        angle_x = torch.tensor(angle_x * torch.pi / 180, dtype=torch.float32)
        angle_y = torch.tensor(angle_y * torch.pi / 180, dtype=torch.float32)
        angle_z = torch.tensor(angle_z * torch.pi / 180, dtype=torch.float32)

        # Build rotation matrix
        R = torch.eye(3, dtype=torch.float32).to(device)
        if angle_x.item() != 0:
            R = R @ rotation_matrix_x(angle_x).to(device)
        if angle_y.item() != 0:
            R = R @ rotation_matrix_y(angle_y).to(device)
        if angle_z.item() != 0:
            R = R @ rotation_matrix_z(angle_z).to(device)

        # Apply rotation to this molecule's positions
        rotated_data.pos[mask] = data.pos[mask] @ R.T

    return rotated_data


# Create data loaders with augmentation
class RotationAugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, augment=True):
        self.dataset = dataset
        self.augment = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx].clone()
        if self.augment:
            data = random_rotation(data)
        return data


def load_QM9(root="../data/QM9", batch_size=64, augment=False, seed=42):
    dataset = QM9(root=root)

    # Random 80-10-10 split
    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)

    # Generate random permutation with fixed seed
    torch.manual_seed(seed)
    indices = torch.randperm(n_total).tolist()

    train_dataset = dataset[indices[:n_train]]
    val_dataset = dataset[indices[n_train : n_train + n_val]]
    test_dataset = dataset[indices[n_train + n_val :]]

    if augment:
        train_dataset = RotationAugmentedDataset(train_dataset, augment=True)
        val_dataset = RotationAugmentedDataset(val_dataset, augment=False)
        test_dataset = RotationAugmentedDataset(test_dataset, augment=False)

    train_loader = pyg_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = pyg_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = pyg_dataloader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


# Split dataset deterministically
def split_dataset(dataset, train_ratio=0.9, seed=42):
    torch.manual_seed(seed)
    total_len = len(dataset)
    train_len = int(total_len * train_ratio)
    test_len = total_len - train_len
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_len, test_len]
    )
    return train_dataset, test_dataset


def rotation_matrix_x(angle):
    """Create rotation matrix around x-axis"""
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    return torch.tensor(
        [[1, 0, 0], [0, cos_a, -sin_a], [0, sin_a, cos_a]], dtype=torch.float32
    )


def rotation_matrix_y(angle):
    """Create rotation matrix around y-axis"""
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    return torch.tensor(
        [[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]], dtype=torch.float32
    )


def rotation_matrix_z(angle):
    """Create rotation matrix around z-axis"""
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    return torch.tensor(
        [[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=torch.float32
    )


def rotate_pyg_batch(batch, angle_x=0, angle_y=0, angle_z=0):
    """
    Rotate molecule coordinates in a PyG batch by specified angles (in degrees)

    Args:
        batch: PyG batch object with .pos attribute
        angle_x, angle_y, angle_z: rotation angles in degrees

    Returns:
        batch with rotated .pos coordinates
    """
    device = batch.pos.device

    # Convert degrees to radians
    angle_x = torch.tensor(angle_x * torch.pi / 180, dtype=torch.float32)
    angle_y = torch.tensor(angle_y * torch.pi / 180, dtype=torch.float32)
    angle_z = torch.tensor(angle_z * torch.pi / 180, dtype=torch.float32)

    # Combine rotation matrices
    R = torch.eye(3, dtype=torch.float32).to(device)
    if angle_x.item() != 0:
        R = R @ rotation_matrix_x(angle_x).to(device)
    if angle_y.item() != 0:
        R = R @ rotation_matrix_y(angle_y).to(device)
    if angle_z.item() != 0:
        R = R @ rotation_matrix_z(angle_z).to(device)

    # Clone batch and apply rotation
    rotated_batch = batch.clone()
    rotated_batch.pos = batch.pos @ R.T
    return rotated_batch


class CPU_Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        else:
            return super().find_class(module, name)


def load_adit(data_dir: str = "../data"):
    # Dataset metadata (required for loading ckpt)
    hf_hub_download(
        repo_id="chaitjo/MP20_ADiT",
        filename="raw/all.csv",
        repo_type="dataset",
        local_dir=f"{data_dir}/mp_20",
    )

    # VAE checkpoint
    hf_hub_download(
        repo_id="chaitjo/all-atom-diffusion-transformer",
        filename="vae.ckpt",
        local_dir=f"{data_dir}",
    )

    # LDM checkpoint
    hf_hub_download(
        repo_id="chaitjo/all-atom-diffusion-transformer",
        filename="ldm.ckpt",
        local_dir=f"{data_dir}",
    )

    model = LatentDiffusionLitModule.load_from_checkpoint(
        f"{data_dir}/ldm.ckpt",
        autoencoder_ckpt=f"{data_dir}/vae.ckpt",
        sampling=DictConfig(
            {
                "cfg_scale": 2.0,
                "num_samples": 1000,
                "batch_size": 100,
                "data_dir": data_dir,
                "visualize": True,
                "save_dir": data_dir,
                "removeHs": False,  # only retain heavy atoms (for molecules)
            }
        ),
    )
    model.eval()
    return model


def create_grouped_shift_matrix(groups):
    """
    Create a matrix that shifts elements with the same group ID to the right by one position
    among themselves (circular), while leaving group 0 elements unchanged.

    Args:
        n: Size of the vector/matrix
        groups: Integer tensor of size n indicating group membership

    Returns:
        torch.Tensor: An n×n matrix for grouped circular shift
    """
    n = groups.size(0)
    shift_matrix = torch.eye(n)  # Start with identity (no change by default)

    # Get unique group IDs, excluding 0
    unique_groups = torch.unique(groups)
    unique_groups = unique_groups[unique_groups != 0]

    for group_id in unique_groups:
        # Get indices for this group
        group_indices = torch.where(groups == group_id)[0]

        if (
            len(group_indices) > 1
        ):  # Only shift if there are at least 2 elements in group
            # Create circular shift among the group indices
            for i, idx in enumerate(group_indices):
                prev_idx = group_indices[(i - 1) % len(group_indices)]
                shift_matrix[idx, idx] = 0  # Remove identity for this position
                shift_matrix[idx, prev_idx] = 1  # Shift from previous position in group

    return shift_matrix


def stable_rank(M):
    """
    Compute the stable rank of a matrix.

    Stable rank is defined as ||M||_F^2 / ||M||_2^2, where:
    - ||M||_F is the Frobenius norm (sqrt of sum of squared singular values)
    - ||M||_2 is the spectral norm (largest singular value)

    It approximates the number of "effective" dimensions in the matrix.

    Args:
        M: torch.Tensor or np.ndarray, the input matrix

    Returns:
        float: The stable rank value
    """
    if isinstance(M, np.ndarray):
        M = torch.from_numpy(M)

    frobenius_norm = torch.norm(M, p="fro")
    spectral_norm = torch.linalg.matrix_norm(M, ord=2)

    return (frobenius_norm**2 / spectral_norm**2).item()


def effective_rank(M):
    """
    Compute the effective rank of a matrix using the entropy of normalized singular values.

    Effective rank is defined as exp(H(p)), where H is the Shannon entropy and p is the
    probability distribution formed by normalizing the singular values.

    Args:
        M: torch.Tensor or np.ndarray, the input matrix

    Returns:
        float: The effective rank value
    """
    if isinstance(M, np.ndarray):
        M = torch.from_numpy(M)

    # Compute singular values
    singular_values = torch.linalg.svdvals(M)

    # Normalize to form a probability distribution
    sv_sum = singular_values.sum()
    if sv_sum == 0:
        return 0.0

    p = singular_values / sv_sum

    # Compute Shannon entropy (filter out zeros to avoid log(0))
    p_nonzero = p[p > 0]
    entropy = -(p_nonzero * torch.log(p_nonzero)).sum()

    return torch.exp(entropy).item()


def max_mean_cosine_similarity(M1, M2):
    """
    Compute the mean cosine similarity using optimal bipartite matching.

    Uses the Hungarian algorithm to find the optimal one-to-one matching between
    rows of M1 and M2 that maximizes total cosine similarity. If one matrix has
    fewer rows, it matches each row to a unique row in the larger matrix.

    Args:
        M1: torch.Tensor or np.ndarray of shape (n1, d)
        M2: torch.Tensor or np.ndarray of shape (n2, d)

    Returns:
        float: The mean cosine similarity of the optimal matching
    """
    if isinstance(M1, np.ndarray):
        M1 = torch.from_numpy(M1)
    if isinstance(M2, np.ndarray):
        M2 = torch.from_numpy(M2)

    # Normalize rows
    M1_norm = M1 / (torch.norm(M1, dim=1, keepdim=True) + 1e-8)
    M2_norm = M2 / (torch.norm(M2, dim=1, keepdim=True) + 1e-8)

    # Compute cosine similarity matrix (n1 x n2)
    cosine_sims = M1_norm @ M2_norm.T

    # Convert to numpy for scipy's linear_sum_assignment
    # We need to negate because linear_sum_assignment minimizes cost
    cost_matrix = -cosine_sims.cpu().numpy()

    # Find optimal matching
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Compute mean of matched similarities
    matched_sims = cosine_sims[row_ind, col_ind]
    return matched_sims.mean().item()


def mutual_coherence(matrix):
    """
    Compute average and max mutual coherence between rows of a matrix.

    Mutual coherence measures correlation between normalized rows.

    Args:
        matrix: torch.Tensor of shape (n_rows, n_cols)

    Returns:
        dict with keys 'avg_mutual_coherence' and 'max_mutual_coherence'
    """
    row_norms = torch.norm(matrix, dim=1, keepdim=True)
    normalized_matrix = matrix / (row_norms + 1e-8)
    correlations = torch.mm(normalized_matrix, normalized_matrix.t())
    n_rows = matrix.shape[0]
    triu_indices = torch.triu_indices(n_rows, n_rows, offset=1)
    off_diagonal_correlations = correlations[triu_indices[0], triu_indices[1]]
    abs_correlations = torch.abs(off_diagonal_correlations)

    avg_coherence = abs_correlations.mean().item()
    max_coherence = abs_correlations.max().item()

    return {"avg": avg_coherence, "max": max_coherence}


def add_char_to_str_list(lst: List[str], char: str) -> List[str]:
    return [s + char for s in lst]


def get_cyclic_group_rep(order: int, dim: int, device: torch.device) -> torch.Tensor:
    # Create a rotation matrix in 2D by an angle 2*pi/k
    angle = 2 * np.pi / order
    R = torch.tensor(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], device=device
    )

    # Build block diagonal matrix
    blocks = []
    num_blocks = dim // 2
    for _ in range(num_blocks):
        blocks.append(R)

    # If d is odd, append a [1] block so that M is d x d
    if dim % 2 == 1:
        blocks.append(torch.tensor([[1.0]], device=device))

    M = torch.block_diag(*blocks).float()
    return M


def append_dict_lists(target: Dict[str, Any], source: Dict[str, Any]):
    for key, val in source.items():
        target.setdefault(key, []).append(val)


def get_max_act_inputs(
    latents: torch.Tensor,
    latent_idx: int,
    dataloader: torch.utils.data.DataLoader,
    n: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes which inputs activate a certain latent the most.

    Args:
        latents (torch.Tensor): (n_inputs x latent_dim) latent activations
        latent_idx (int): which latent to consider
        dataloader (torch.utils.data.DataLoader): where the inputs are from
        n (int, optional): How many inputs to return . Defaults to 10.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: top inputs and activation values
    """
    activations = latents[:, latent_idx]
    top_values, top_indices = torch.topk(activations, n, largest=True)
    top_inputs = torch.stack([dataloader.dataset[i][0] for i in top_indices.tolist()])
    return top_inputs, top_values


# based on https://github.com/3b1b/videos/blob/master/_2024/transformers/almost_orthogonal.py
def orthogonalize(num_vectors: int, vector_len: int) -> torch.Tensor:
    "Try to make the embeddings as orthogonal as possible, putting vectors into superposition if necessary"
    embeddings = torch.randn(num_vectors, vector_len)
    embeddings.requires_grad_(False)
    embeddings /= embeddings.norm(p=2, dim=1, keepdim=True)  # Normalize
    embeddings.requires_grad_(True)
    num_vectors = embeddings.shape[0]

    # Set up an Optimization loop to create nearly-perpendicular vectors
    optimizer = torch.optim.Adam([embeddings], lr=0.01)  # type: ignore
    num_steps = 250

    losses = []

    big_id = torch.eye(num_vectors, num_vectors)

    for step_num in range(num_steps):
        optimizer.zero_grad()

        dot_products = embeddings @ embeddings.T
        # Punish deviation from orthogonal
        diff = dot_products - big_id
        loss = diff.abs().pow(2).sum()
        # Extra incentive to keep rows normalized
        loss += num_vectors * diff.diag().pow(2).sum()

        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    embeddings = embeddings / embeddings.norm(p=2, dim=1, keepdim=True)
    # embeddings.requires_grad_(False)
    return embeddings.detach().clone()


def load_mnist(batch_size=64, train=True, root="./data"):
    """
    Load regular MNIST dataset without rotations

    Args:
        batch_size: Batch size for DataLoader
        train: Whether to load training or test set
        root: Root directory for dataset

    Returns:
        DataLoader with regular MNIST images
    """
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    dataset = MNIST(root=root, train=train, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=train)

    return dataloader


class ShapeDataset(Dataset):
    def __init__(self, num_samples: int = 1000, image_size: int = 64, seed: int = 42):
        """
        Dataset of black and white images with 4 shapes (one per quadrant).
        All shapes are NOT invariant to 90-degree rotations.
        Shape sizes scale proportionally with image size.

        Args:
            num_samples: Number of images to generate
            image_size: Size of images (default 64x64)
            seed: Random seed for reproducibility
        """
        self.num_samples = num_samples
        self.image_size = image_size
        self.quadrant_size = image_size // 2
        self.shape_size = max(4, image_size // 5)  # Scale with image size, minimum 4

        # Set random seed
        np.random.seed(seed)
        random.seed(seed)

        self.shapes = {
            0: "star",
            1: "pentagon",
            2: "triangle",
            3: "upwards_arrow",
            4: "sideways_rectangle",
            5: "diagonal_line",
            6: "half_circle",
            7: "square_missing_edge",
        }

        self.images = []
        self.labels = []

        for i in range(num_samples):
            image, label = self._generate_image()
            self.images.append(image)
            self.labels.append(label)

    def _draw_shape(
        self, canvas: np.ndarray, shape_id: int, center: Tuple[int, int], size: int = 12
    ):
        """Draw a filled shape on the canvas at the specified center."""
        cx, cy = center

        if shape_id == 0:  # Star (filled)
            # Create a 5-pointed star
            outer_radius = size
            inner_radius = int(size * 0.4)

            # Calculate 5 outer points and 5 inner points
            angles = np.linspace(0, 2 * np.pi, 11)[:-1]  # 10 points (5 outer + 5 inner)
            star_points = []

            for i in range(10):
                if i % 2 == 0:  # Outer point
                    r = outer_radius
                else:  # Inner point
                    r = inner_radius
                angle = angles[i] - np.pi / 2  # Start from top
                x = cx + int(r * np.cos(angle))
                y = cy + int(r * np.sin(angle))
                star_points.append([x, y])

            pts = np.array(star_points, np.int32)
            cv2.fillPoly(canvas, [pts], 255)

        elif shape_id == 1:  # Pentagon
            # Create a regular pentagon
            angles = np.linspace(0, 2 * np.pi, 6)[:-1] - np.pi / 2  # Start from top
            pentagon_points = []

            for angle in angles:
                x = cx + int(size * np.cos(angle))
                y = cy + int(size * np.sin(angle))
                pentagon_points.append([x, y])

            pts = np.array(pentagon_points, np.int32)
            cv2.fillPoly(canvas, [pts], 255)

        elif shape_id == 2:  # Triangle (pointing up)
            pts = np.array(
                [[cx, cy - size], [cx - size, cy + size], [cx + size, cy + size]],
                np.int32,
            )
            cv2.fillPoly(canvas, [pts], 255)

        elif shape_id == 3:  # Upwards facing arrow
            # Arrow head
            arrow_pts = np.array(
                [
                    [cx, cy - size],
                    [cx - size // 2, cy - size // 2],
                    [cx - size // 4, cy - size // 2],
                    [cx - size // 4, cy + size // 2],
                    [cx + size // 4, cy + size // 2],
                    [cx + size // 4, cy - size // 2],
                    [cx + size // 2, cy - size // 2],
                ],
                np.int32,
            )
            cv2.fillPoly(canvas, [arrow_pts], 255)

        elif shape_id == 4:  # Sideways rectangle (wider than tall)
            width = int(size * 1.5)
            height = int(size * 0.7)
            cv2.rectangle(
                canvas,
                (cx - width // 2, cy - height // 2),
                (cx + width // 2, cy + height // 2),
                255,
                -1,
            )

        elif shape_id == 5:  # Diagonal line (from bottom-left to top-right) - shorter
            thickness = size // 4
            line_size = int(size * 0.7)  # Make diagonal line 30% shorter
            # Draw thick diagonal line
            cv2.line(
                canvas,
                (cx - line_size, cy + line_size),
                (cx + line_size, cy - line_size),
                255,
                thickness,
            )

        elif shape_id == 6:  # Half circle (top half)
            # Draw full circle then cover bottom half
            cv2.circle(canvas, (cx, cy), size, 255, -1)
            cv2.rectangle(canvas, (cx - size, cy), (cx + size, cy + size), 0, -1)

        elif shape_id == 7:  # Square with one edge missing (right edge)
            # Draw three sides of a square
            thickness = size // 6
            # Top edge
            cv2.rectangle(
                canvas,
                (cx - size, cy - size),
                (cx + size, cy - size + thickness),
                255,
                -1,
            )
            # Left edge
            cv2.rectangle(
                canvas,
                (cx - size, cy - size),
                (cx - size + thickness, cy + size),
                255,
                -1,
            )
            # Bottom edge
            cv2.rectangle(
                canvas,
                (cx - size, cy + size - thickness),
                (cx + size, cy + size),
                255,
                -1,
            )

    def _generate_image(self) -> Tuple[np.ndarray, List[int]]:
        """Generate a single image with 4 shapes (one per quadrant)."""
        # Create black canvas
        image = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        # Select 4 shapes (can be duplicates)
        selected_shapes = [random.randint(0, 7) for _ in range(4)]

        # Define quadrant centers
        quad_centers = [
            (self.quadrant_size // 2, self.quadrant_size // 2),  # Top-left
            (
                self.quadrant_size + self.quadrant_size // 2,
                self.quadrant_size // 2,
            ),  # Top-right
            (
                self.quadrant_size // 2,
                self.quadrant_size + self.quadrant_size // 2,
            ),  # Bottom-left
            (
                self.quadrant_size + self.quadrant_size // 2,
                self.quadrant_size + self.quadrant_size // 2,
            ),  # Bottom-right
        ]

        # Draw shapes in each quadrant
        for i, (shape_id, center) in enumerate(zip(selected_shapes, quad_centers)):
            self._draw_shape(image, shape_id, center, size=self.shape_size)

        return image, selected_shapes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = (
            torch.FloatTensor(self.images[idx]).unsqueeze(0) / 255.0
        )  # Normalize to [0, 1]
        label = torch.LongTensor(self.labels[idx])
        return image, label

    def visualize_samples(self, num_samples: int = 8):
        """Visualize random samples from the dataset."""
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.flatten()

        for i in range(num_samples):
            idx = random.randint(0, len(self) - 1)
            image, label = self[idx]

            axes[i].imshow(image.squeeze(), cmap="gray")
            shape_names = [self.shapes[l.item()] for l in label]
            axes[i].set_title(f"Shapes: {shape_names}")
            axes[i].axis("off")

        plt.tight_layout()
        plt.show()

    def visualize_shape_dictionary(self):
        """Visualize all 8 shapes in the dictionary."""
        fig, axes = plt.subplots(1, 8, figsize=(12, 2))
        axes = axes.flatten()

        for shape_id in range(8):
            # Create a single image with just this shape
            image = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
            center = (self.image_size // 2, self.image_size // 2)
            self._draw_shape(image, shape_id, center, size=16)

            axes[shape_id].imshow(image, cmap="viridis")
            axes[shape_id].axis("off")

        plt.tight_layout()
        plt.show()


class OneHotShapeDataset(Dataset):
    """Dataset that returns one-hot encoded labels for shape presence."""

    def __init__(self, shape_dataset: ShapeDataset):
        self.shape_dataset = shape_dataset
        self.num_shapes = len(shape_dataset.shapes)

    def __len__(self):
        return len(self.shape_dataset)

    def __getitem__(self, idx):
        image, quadrant_labels = self.shape_dataset[idx]

        # Create one-hot encoding for shape presence
        one_hot = torch.zeros(self.num_shapes)
        for shape_id in quadrant_labels:
            one_hot[shape_id] = 1.0

        return image, one_hot

    def visualize_samples_with_onehot(self, num_samples: int = 4):
        """Visualize samples with their one-hot encodings."""
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes = axes.flatten()

        for i in range(num_samples):
            idx = random.randint(0, len(self) - 1)
            image, one_hot = self[idx]

            # Get shape names for present shapes
            present_shapes = [
                self.shape_dataset.shapes[j]
                for j in range(self.num_shapes)
                if one_hot[j] == 1
            ]

            axes[i].imshow(image.squeeze(), cmap="gray")
            axes[i].set_title(f"Present: {present_shapes}")
            axes[i].axis("off")

        plt.tight_layout()
        plt.show()


def get_wandb_runs_df(
    project_name,
    name_contains: str = None,
    entity=None,
    api_key_env_var="WANDB_API_KEY",
):
    """
    Get runs dataframe from wandb for a project.

    Args:
        project_name (str): Name of the wandb project
        entity (str, optional): Entity/username. If None, uses default entity
        api_key_env_var (str): Environment variable name containing the API key

    Returns:
        pd.DataFrame: DataFrame containing run data with flattened columns
    """
    # Get API key from environment variable
    # api_key = os.getenv(api_key_env_var)
    # if not api_key:
    #     raise ValueError(f"API key not found in environment variable '{api_key_env_var}'")

    # Initialize wandb API
    api = wandb.Api(api_key="b14cce02c5ec4a5f729fe87a2c0be14331b916e4")

    filters = {"display_name": {"$regex": name_contains}} if name_contains else None

    # Get runs from project
    if entity:
        runs = api.runs(f"{entity}/{project_name}", filters=filters)
    else:
        runs = api.runs(project_name, filters=filters)

    # Convert to dataframe
    runs_data = []
    for run in tqdm(runs):
        if name_contains is not None and name_contains not in run.name:
            continue

        row = {
            "id": run.id,
            "name": run.name,
            "state": run.state,
            "created_at": run.created_at,
            "tags": run.tags,
        }

        # Add config parameters as separate columns
        for key, value in run.config.items():
            row[key] = value

        # Add summary metrics as separate columns
        for key, value in run.summary._json_dict.items():
            # Check if the value is an image reference
            if (
                isinstance(value, dict)
                and "_type" in value
                and value["_type"] == "image-file"
            ):
                # Download the image and convert to numpy array
                try:
                    import io
                    from PIL import Image

                    image_file = run.file(value["path"])
                    image_bytes = image_file.download(replace=True)

                    # Load image and convert to numpy array
                    img = Image.open(image_file.name)
                    row[key] = np.array(img)
                except Exception as e:
                    print(f"Failed to download image {key} for run {run.name}: {e}")
                    row[key] = None
            else:
                row[key] = value

        runs_data.append(row)

    return pd.DataFrame(runs_data)


def reinit_sparse_autoencoder(sae, random_seed: Optional[int] = None):
    """
    Reinitialize a Sparse Autoencoder's weights.

    Args:
        sae: The SAE instance to reinitialize
        random_seed: Optional random seed for reproducible initialization
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)

    with torch.no_grad():
        # Reinitialize encoder weights
        if hasattr(sae, "encoder"):
            if isinstance(sae.encoder, nn.Linear):
                # Linear encoder
                nn.init.xavier_uniform_(sae.encoder.weight)
                if sae.encoder.bias is not None:
                    nn.init.zeros_(sae.encoder.bias)
            elif isinstance(sae.encoder, nn.Sequential):
                # Sequential encoder (nonlinear)
                for layer in sae.encoder:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)
            else:
                # Residual encoder
                for module in sae.encoder.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight)
                        if module.bias is not None:
                            nn.init.zeros_(module.bias)

        # Reinitialize decoder weights
        if hasattr(sae, "decoder") and hasattr(sae.decoder, "decoder"):
            if isinstance(sae.decoder.decoder, nn.Linear):
                # Linear decoder
                nn.init.xavier_uniform_(sae.decoder.decoder.weight)
                if sae.decoder.decoder.bias is not None:
                    nn.init.constant_(
                        sae.decoder.decoder.bias, sae.config.decoder_bias_init
                    )
            elif isinstance(sae.decoder.decoder, nn.Sequential):
                # Sequential decoder (nonlinear)
                for layer in sae.decoder.decoder:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)

        # Handle tied weights if applicable
        if hasattr(sae.config, "tied_weights") and sae.config.tied_weights:
            if hasattr(sae, "encoder") and isinstance(sae.encoder, nn.Linear):
                sae.decoder.decoder.weight = nn.Parameter(sae.encoder.weight.t())

        # Normalize decoder weights if constraint is enabled
        if (
            hasattr(sae.config, "constraint_decoder_unit_norm")
            and sae.config.constraint_decoder_unit_norm
        ):
            sae.normalize_decoder_weights()

    print(
        f"Reinitialized SAE with input_dim={sae.config.input_dim}, latent_dim={sae.config.latent_dim}"
    )
    return sae
