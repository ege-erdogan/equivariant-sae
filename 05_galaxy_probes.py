import sys
import os
from datetime import datetime

sys.path.insert(0, "..")
from parser import parse_args
import torch
import numpy as np
from utils import get_wandb_runs_df
from tqdm import tqdm
import pandas as pd
import torch.nn as nn
from sae import TopKSAE
from probes import train_galaxy_probes
from torch.utils.data import DataLoader, TensorDataset
from overcomplete.sae import RATopKSAE, MLPEncoder


args = parse_args()


@torch.no_grad()
def get_truncated_recons_variance(
    sae, latents, targets, topk, device, M=None, orders=None
):
    """
    Compute SAE reconstructions using only top-k features selected by
    variance across class centroids (same criterion as train_galaxy_probes).

    Args:
        sae: SAE model with decode method
        latents: numpy array of shape (N, S, D) or (N, D)
        targets: numpy array of shape (N,)
        topk: number of features to keep
        device: torch device
        M: optional transform matrix for equivariant SAEs (rotation by 90 deg)
        orders: optional numpy array of rotation orders (0, 1, 2, 3) for each sample

    Returns:
        numpy array of reconstructions from truncated latents
    """
    # Average over spatial dimension if 3D
    if latents.ndim == 3:
        latents_avg = latents.mean(axis=1)
    else:
        latents_avg = latents

    # Handle inf/nan
    latents_avg = np.nan_to_num(latents_avg, nan=0.0, posinf=0.0, neginf=0.0)

    # Compute class centroids and select top-k by variance
    unique_classes = np.unique(targets)
    centroids = np.array(
        [latents_avg[targets == c].mean(axis=0) for c in unique_classes]
    )
    centroid_variances = np.var(centroids, axis=0)
    topk_indices = np.argsort(centroid_variances)[-topk:]

    # Create truncated latents (zero out non-selected features)
    truncated_latents = np.zeros_like(latents_avg)
    truncated_latents[:, topk_indices] = latents_avg[:, topk_indices]

    # Decode to get reconstructions
    truncated_latents_tensor = torch.tensor(truncated_latents, dtype=torch.float32).to(
        device
    )
    with torch.no_grad():
        recons = sae.decode(truncated_latents_tensor)

    # Apply M^order transformation for equivariant SAEs
    if M is not None and orders is not None:
        # Precompute M^0, M^1, M^2, M^3
        Mks = [torch.eye(M.size(0), device=device)]
        for k in range(1, 4):
            Mks.append(Mks[-1] @ M)

        # Apply rotation by grouping samples with the same order
        orders_arr = np.asarray(orders)
        for k in range(4):
            mask = orders_arr == k
            if mask.any():
                recons[mask] = recons[mask] @ Mks[k]

    return recons.cpu().numpy()


def load_models(name, device):
    base_path = f"./models/galaxy/{name}"
    transform_matrix_path = f"{base_path}/transform_matrix.pt"

    if os.path.exists(transform_matrix_path):
        transform_matrix = torch.load(transform_matrix_path, map_location=device)
    else:
        transform_matrix = None

    sae_latent_dim = int(name.split("_")[-1])
    sae_topk = int(name.split("_")[-2])
    input_dim = 160

    if "archetypal" in name:
        n_clusters = 1_024
        sae_model = torch.load(f"{base_path}/model.pt", map_location=device)

        nonlinear_encoder = MLPEncoder(
            input_shape=input_dim,
            n_components=sae_latent_dim,
            hidden_dim=128,
            norm_layer=nn.Identity,
            output_activation=nn.Identity,  # don't do relu before topk
            nb_blocks=2,
        ).to(device)

        sae = RATopKSAE(
            input_shape=input_dim,
            points=torch.empty((n_clusters, input_dim)),
            nb_concepts=sae_latent_dim,
            top_k=sae_topk,
            encoder_module=nonlinear_encoder,
        )
        sae.load_state_dict(sae_model)
        sae = sae.to(device)
    else:
        sae = TopKSAE(
            topk=sae_topk,
            input_dim=input_dim,
            latent_dim=sae_latent_dim,
            enc_hidden_dim=128,
            use_pre_encoder_bias=True,
            constrain_unit_decoder=True,
            activation_catcher=None,
            device=device,
        )
        state_dict = torch.load(f"{base_path}/model.pt", map_location=device)
        sae.load_state_dict(state_dict)

    return sae, transform_matrix


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

runs_list = [
    d
    for d in os.listdir("./models/galaxy")
    if os.path.isdir(os.path.join("./models/galaxy", d))
]

BATCH_SIZE = 16

results = []
for idx, name in tqdm(list(enumerate(runs_list))):
    sae, M = load_models(name, device=device)

    data_path = "./data"
    train_data = torch.load(
        os.path.join(data_path, f"20_rotation_dataset_hook1_train.pt")
    )
    test_data = torch.load(
        os.path.join(data_path, f"20_rotation_dataset_hook1_test.pt")
    )

    N_BATCHES = 512
    n_samples = N_BATCHES * BATCH_SIZE

    sae_trainloader = DataLoader(
        TensorDataset(
            train_data["activations"][:n_samples],
            train_data["labels"][:n_samples],
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    sae_testloader = DataLoader(
        TensorDataset(
            test_data["activations"][:n_samples],
            test_data["labels"][:n_samples],
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    def collect_data(dl):
        """Collect activations, latents, targets, and orders from a dataloader."""
        acts, sae_latents_list, targets, orders_list = [], [], [], []

        with torch.no_grad():
            for x, y in tqdm(dl, leave=False):
                x = x.to(device)
                y = y.to(device)

                for k in range(4):
                    batch_size = x.size(0)
                    all_idx = torch.arange(x.size(0)).int()
                    rot_idx = torch.ones(batch_size).int() * k

                    acts_rot = x[all_idx, rot_idx]

                    acts_rot = acts_rot.reshape(-1, x.size(-1))

                    if "archetypal" in name:
                        _, latents = sae.encode(acts_rot)
                    else:
                        latents = torch.tensor(
                            sae.encode(acts_rot.reshape(-1, acts_rot.size(-1)))
                        ).to(device)

                    if latents.dim() > 2:
                        latents = latents.reshape(
                            acts_rot.size(0), acts_rot.size(1), -1
                        )

                    latents = latents.reshape(x.size(0), -1, latents.size(-1))
                    latents = latents.mean(dim=1)

                    acts_rot = acts_rot.reshape(x.size(0), -1, acts_rot.size(-1))
                    acts_rot = acts_rot.mean(dim=1)

                    acts.append(acts_rot.cpu().numpy())
                    sae_latents_list.append(latents.cpu().numpy())
                    targets.append(y.cpu().numpy())
                    orders_list.append(np.full(y.size(0), k))

        return (
            np.vstack(acts),
            np.concatenate(sae_latents_list),
            np.concatenate(targets),
            np.concatenate(orders_list),
        )

    # Collect train and test data
    train_acts, train_latents, train_targets, train_orders = collect_data(
        sae_trainloader
    )
    test_acts, test_latents, test_targets, test_orders = collect_data(sae_testloader)

    for probe_topk in args.probe_trunc_lengths:
        train_truncated_recons = get_truncated_recons_variance(
            sae,
            train_latents,
            train_targets,
            probe_topk,
            device,
            M=M,
            orders=train_orders,
        )
        test_truncated_recons = get_truncated_recons_variance(
            sae, test_latents, test_targets, probe_topk, device, M=M, orders=test_orders
        )

        for probe_method in ["xgboost", "logistic"]:
            act_probe_evals = train_galaxy_probes(
                train_acts,
                train_targets,
                test_acts,
                test_targets,
                probe_method=probe_method,
            )
            latent_probe_evals = train_galaxy_probes(
                train_latents,
                train_targets,
                test_latents,
                test_targets,
                probe_method=probe_method,
                topk=probe_topk,
            )
            recons_probe_evals = train_galaxy_probes(
                train_truncated_recons,
                train_targets,
                test_truncated_recons,
                test_targets,
                probe_method=probe_method,
            )

            results_row = {}
            results_row["probe_method"] = probe_method
            results_row["probe_topk"] = probe_topk

            for k, v in act_probe_evals.items():
                results_row[f"act_{k}"] = v
            for k, v in latent_probe_evals.items():
                results_row[f"latent_{k}"] = v
            for k, v in recons_probe_evals.items():
                results_row[f"recons_{k}"] = v

            results_row["method"] = name.split("_")[0]
            results_row["equiv_loss_type"] = name.split("_")[1]
            results_row["sae_topk"] = name.split("_")[-2]

            results.append(results_row)

results_df = pd.DataFrame(results)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_df.to_csv(f"probe_results/galaxy_{timestamp}.csv")
