import warnings
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.linalg import matrix_power as matpow
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from toy_model import ToyModelOfEquivariance
from utils import max_mean_cosine_similarity

device = torch.device("cpu")


# ---- Model ----


class GroupCrosscoder(nn.Module):
    def __init__(
        self,
        input_dim,
        latent_dim,
        group_size,
        topk,
        hidden_dim=64,
        device=torch.device("cpu"),
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.group_size = group_size
        self.topk = topk

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim, device=device),
        )
        self.decoder = nn.Linear(latent_dim, group_size * input_dim, device=device)

    def encode(self, x0):
        z = self.encoder(x0)
        k = min(self.topk, z.shape[-1])
        topk_vals, topk_idx = z.topk(k, dim=-1)
        z_sparse = torch.zeros_like(z)
        z_sparse.scatter_(-1, topk_idx, topk_vals)
        return z_sparse

    def forward(self, x0):
        z = self.encode(x0)
        x_hat = self.decoder(z)
        return x_hat, z


# ---- Training ----


def build_group_target(x0, M, orbit_size):
    blocks = [x0 @ matpow(M, k) for k in range(orbit_size)]
    return torch.cat(blocks, dim=-1)


def train_crosscoder(
    model, trainloader, M, orbit_size, epochs, lr=5e-4, lambda_sp=1e-4
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in tqdm(range(epochs), desc="  training"):
        for (x0,) in trainloader:
            x0 = x0.to(device)
            target = build_group_target(x0, M, orbit_size)
            x_hat, z = model(x0)

            recon_loss = F.mse_loss(x_hat, target)
            decoder_col_norms = model.decoder.weight.norm(dim=0)
            sparsity_loss = (z.abs() * decoder_col_norms.unsqueeze(0)).mean()
            loss = recon_loss + lambda_sp * sparsity_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# ---- Probes ----


def compute_probe_f1(latents_np, firings_np, k=1):
    warnings.filterwarnings("ignore")
    n_features = firings_np.shape[1]
    diag_f1_scores = []

    for i in range(n_features):
        y = firings_np[:, i]
        if len(np.unique(y)) < 2:
            continue
        pos_mask, neg_mask = y == 1, y == 0
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue

        mean_diff = np.abs(latents_np[pos_mask].mean(0) - latents_np[neg_mask].mean(0))
        top_k_idx = np.argsort(mean_diff)[-k:]
        X = latents_np[:, top_k_idx] + 1e-8

        probe = LogisticRegression(max_iter=1000, random_state=42)
        probe.fit(X, y)
        diag_f1_scores.append(f1_score(y, probe.predict(X)))

    return np.mean(diag_f1_scores) if diag_f1_scores else 0.0


# ---- Eval ----


@torch.no_grad()
def evaluate(
    model,
    testloader,
    M,
    orbit_size,
    test_firings,
    batch_size,
    true_features,
    dim_feature,
):
    total_mse = 0
    n_batches = 0
    canonical_latents, canonical_firings = [], []
    all_rot_latents, all_rot_firings = [], []

    for i, (x0,) in enumerate(testloader):
        x0 = x0.to(device)
        firings = test_firings[i * batch_size : (i + 1) * batch_size]

        x_hat, z = model(x0)
        target = build_group_target(x0, M, orbit_size)
        total_mse += F.mse_loss(x_hat, target).item()

        canonical_latents.append(z)
        canonical_firings.append(firings)

        for k in range(orbit_size):
            x_rot = x0 @ matpow(M, k)
            z_rot = model.encode(x_rot)
            all_rot_latents.append(z_rot)
            all_rot_firings.append(firings)

        n_batches += 1

    # Dictionary metrics (canonical block)
    dictionary = model.decoder.weight[:dim_feature, :].T

    rot_features = torch.cat(
        [true_features @ matpow(M, k) for k in range(orbit_size)]
    ).to(device)

    mmcs = max_mean_cosine_similarity(dictionary, true_features)
    mmcs_rot = max_mean_cosine_similarity(dictionary, rot_features)

    # Probes
    can_lat_np = torch.cat(canonical_latents).cpu().numpy()
    can_fir_np = torch.cat(canonical_firings).cpu().numpy()
    rot_lat_np = torch.cat(all_rot_latents).cpu().numpy()
    rot_fir_np = torch.cat(all_rot_firings).cpu().numpy()

    return {
        "avg_mse": total_mse / n_batches,
        "mmcs": mmcs,
        "mmcs_rot": mmcs_rot,
        "probe_canonical_top1_f1": compute_probe_f1(can_lat_np, can_fir_np, k=1),
        "probe_canonical_top4_f1": compute_probe_f1(can_lat_np, can_fir_np, k=4),
        "probe_allrot_top1_f1": compute_probe_f1(rot_lat_np, rot_fir_np, k=1),
        "probe_allrot_top4_f1": compute_probe_f1(rot_lat_np, rot_fir_np, k=4),
    }


# ---- Main ----

DIM_FEATURE = 16
BATCH_SIZE = 128
BASE_EPOCHS = 256
TOPK = 3
HIDDEN_DIM = 64
LR = 5e-4
LAMBDA_SP = 1e-4

SEEDS = [42, 32, 23]
ORBIT_SIZES = [4, 8, 16, 32]
N_FEATURES_LIST = [8, 16, 18, 32]

results = []

for seed in SEEDS:
    for n_features in N_FEATURES_LIST:
        for orbit_size in ORBIT_SIZES:
            print(f"seed={seed}, n_features={n_features}, orbit_size={orbit_size}")

            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)

            experiment = ToyModelOfEquivariance(
                n_features=n_features,
                dim_features=DIM_FEATURE,
                orbit_size=orbit_size,
                device=device,
                seed=seed,
            )

            experiment.true_features = experiment.true_features.float()
            experiment.M = experiment.M.float()

            trainloader, testloader, _, _ = experiment.get_loaders(
                batch_size=BATCH_SIZE,
                n_train_batches=1024,
                n_eval_batches=256,
            )

            DIVIDED = True

            epochs = BASE_EPOCHS
            if DIVIDED:
                epochs = BASE_EPOCHS // orbit_size

            crosscoder = GroupCrosscoder(
                input_dim=DIM_FEATURE,
                latent_dim=n_features,
                group_size=orbit_size,
                topk=TOPK,
                hidden_dim=HIDDEN_DIM,
                device=device,
            )

            train_crosscoder(
                crosscoder,
                trainloader,
                experiment.M,
                orbit_size,
                epochs=epochs,
                lr=LR,
                lambda_sp=LAMBDA_SP,
            )

            metrics = evaluate(
                crosscoder,
                testloader,
                experiment.M,
                orbit_size,
                experiment.test_firings,
                BATCH_SIZE,
                experiment.true_features,
                DIM_FEATURE,
            )

            row = {
                "seed": seed,
                "n_features": n_features,
                "orbit_size": orbit_size,
                "epochs": epochs,
                **metrics,
            }
            results.append(row)
            print(
                f"  avg_mse={metrics['avg_mse']:.6f} mmcs={metrics['mmcs']:.4f} "
                f"probe_can_top1={metrics['probe_canonical_top1_f1']:.4f} "
                f"probe_rot_top1={metrics['probe_allrot_top1_f1']:.4f}"
            )

df = pd.DataFrame(results)
filename = f"./probe_results/crosscoder_toy_results{'_divided' if DIVIDED else ''}.csv"
df.to_csv(filename, index=False)
print(f"\nSaved results to {filename}")
print(df.to_string(index=False))
