import sys

sys.path.append("..")

import torch
import torch.nn as nn
import pickle
import random
import numpy as np
from typing import Optional
from torch.utils.data import DataLoader, TensorDataset
from utils import (
    orthogonalize,
    get_cyclic_group_rep,
    create_grouped_shift_matrix,
)
from torch.linalg import matrix_power as matpow
from sae_losses import (
    SAELoss,
    LatentInvarianceLoss,
)
import warnings
from sae import (
    SAEConfig,
    SAETrainer,
    SAE,
    SAETrainerConfig,
)
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from overcomplete.sae import RATopKSAE, train_sae, MLPEncoder, BatchTopKSAE


def nonzero_bernoulli(p):
    """Sample from Bernoulli distribution until at least one element is nonzero."""
    firing = torch.bernoulli(p)
    while firing.sum() == 0:
        firing = torch.bernoulli(p)
    return firing


class ToyModelOfEquivariance:
    def __init__(
        self,
        device,
        n_features: int = 8,
        dim_features: int = 32,
        orbit_size: int = 4,
        seed: Optional[int] = None,
    ):
        self.n_features = n_features
        self.dim_features = dim_features
        self.orbit_size = orbit_size
        self.device = device
        self.seed = seed

        # Set seed for reproducibility
        if seed is not None:
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.p_feature = torch.ones(self.n_features) / self.n_features
        self.true_features = orthogonalize(self.n_features, self.dim_features)

        self.M = get_cyclic_group_rep(self.orbit_size, self.dim_features, self.device)

    def get_loaders(
        self,
        batch_size: int = 128,
        n_train_batches: int = 1_024,
        n_eval_batches: int = 512,
    ):
        # Set seed again for reproducible data generation
        if self.seed is not None:
            torch.manual_seed(self.seed)
            random.seed(self.seed)
            np.random.seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)

        # Sample all data
        n = batch_size * (n_train_batches + n_eval_batches)
        self.firings = torch.stack(
            [nonzero_bernoulli(self.p_feature) for _ in range(n)]
        )
        self.train_firings = self.firings[: n_train_batches * batch_size]
        self.test_firings = self.firings[n_train_batches * batch_size :]
        data = torch.matmul(self.firings, self.true_features)

        # Augment all data
        augmented_data = torch.stack(
            [
                sample
                @ matpow(self.M, torch.randint(0, self.orbit_size, size=(1,)).item())
                for sample in data
            ]
        )

        # Split into train and eval
        n_train = batch_size * n_train_batches
        train_data, eval_data = data[:n_train], data[n_train:]
        aug_train_data, aug_eval_data = (
            augmented_data[:n_train],
            augmented_data[n_train:],
        )

        # Create loaders
        trainloader = DataLoader(
            TensorDataset(train_data), batch_size=batch_size, shuffle=True
        )
        testloader = DataLoader(
            TensorDataset(eval_data), batch_size=batch_size, shuffle=False
        )
        aug_trainloader = DataLoader(
            TensorDataset(aug_train_data), batch_size=batch_size, shuffle=True
        )
        aug_testloader = DataLoader(
            TensorDataset(aug_eval_data), batch_size=batch_size, shuffle=False
        )

        return trainloader, testloader, aug_trainloader, aug_testloader

    def train_SAE(
        self,
        dataloader,
        learning_rate: float,
        latent_dim: int,
        epochs: int = 100,
        activation: str = "topk",
        topk: int = 3,
        sae_type: str = "regular",
        inv_loss_type: str = "original",
        hidden_dim: int = 64,
        encoder_type: str = "nonlinear",
        pre_encoder_bias: bool = False,
        normalize_decoder: bool = False,
        lambda_l1: float = 0.0,
        n_clusters: int = 1,  # for the kmeans distillation step of the archetypal sae
        mp_threshold: float = 0.5,
    ):
        if sae_type == "batchtopk":
            # BatchTopK SAE using overcomplete library
            encoder_module = None
            if encoder_type == "nonlinear":
                encoder_module = MLPEncoder(
                    input_shape=self.dim_features,
                    n_components=latent_dim,
                    hidden_dim=hidden_dim,
                )

            sae = BatchTopKSAE(
                input_shape=self.dim_features,
                nb_concepts=latent_dim,
                top_k=topk,
                threshold_momentum=0.9,
                encoder_module=encoder_module if encoder_type == "nonlinear" else None,
                device=self.device,
            )

            def criterion(x, x_hat, pre_codes, codes, dictionary):
                # Standard MSE reconstruction loss
                loss = (x - x_hat).square().mean()
                return loss

            optimizer = torch.optim.Adam(sae.parameters(), lr=learning_rate)
            logs = train_sae(sae, dataloader, criterion, optimizer, nb_epochs=epochs)
            return sae, logs

        elif "archetypal" in sae_type:
            acts = []
            for x in dataloader:
                x = x[0]
                acts.append(x)
            acts = torch.cat(acts)

            if n_clusters == -1:
                # don't do kmeans distillation
                centroids = acts
            else:
                kmeans = KMeans(n_clusters=n_clusters, random_state=0)
                kmeans.fit(acts)
                centroids = kmeans.cluster_centers_

            nonlinear_encoder = MLPEncoder(
                input_shape=self.dim_features,
                n_components=latent_dim,
                hidden_dim=hidden_dim,
                norm_layer=nn.Identity,
                output_activation=nn.Identity,  # don't do relu before topk
                nb_blocks=2,
            )

            sae = RATopKSAE(
                input_shape=self.dim_features,
                nb_concepts=latent_dim,
                top_k=topk,
                points=torch.tensor(centroids).float(),
                delta=0.1,
                device=self.device,
                encoder_module=(
                    nonlinear_encoder if encoder_type == "nonlinear" else "linear"
                ),
            )

            def criterion(x, x_hat, pre_codes, codes, dictionary):
                loss = (x - x_hat).square().mean()

                # is_dead = ((codes > 0).sum(dim=0) == 0).float().detach()
                # reanim_loss = (pre_codes * is_dead[None, :]).mean()
                # loss -= reanim_loss * 1e-3
                return loss

            optimizer = torch.optim.Adam(sae.parameters(), lr=learning_rate)

            logs = train_sae(
                sae, dataloader, criterion, optimizer, nb_epochs=epochs, monitoring=0
            )
            return sae, logs

        else:
            if "regular" in sae_type:
                loss_fn = SAELoss({"lambda_mse": 1.0, "lambda_l1": lambda_l1})
            elif sae_type == "matryoshka":
                pass

            elif sae_type == "equivariant":

                def batch_transform(batch):
                    """L(x, D(E(Rx)))"""
                    k = torch.randint(0, self.orbit_size, size=(1,)).item()

                    return {
                        "input": batch @ torch.linalg.matrix_power(self.M, k),
                        "latent_transform": torch.eye(
                            self.n_features, device=self.device
                        ),
                        "target": batch,
                    }

                loss_fn = LatentInvarianceLoss(
                    {"lambda_mse": 0.0, "lambda_l1": 0.0, "lambda_inv": 1.0},
                    transform=batch_transform,
                    loss_type=inv_loss_type,
                )

            sae_config = SAEConfig(
                input_dim=self.dim_features,
                latent_dim=latent_dim,
                tied_weights=False,
                constraint_decoder_unit_norm=normalize_decoder,
                activation=activation,
                topk=topk,
                device=self.device,
                model=None,
                hook=None,
                encoder_type=encoder_type,
                hidden_dim=hidden_dim,
                use_pre_encoder_bias=pre_encoder_bias,
            )
            sae = SAE(sae_config)

            sae_trainer_config = SAETrainerConfig(
                sae=sae,
                trainloader=dataloader,
                learning_rate=learning_rate,
                epochs=epochs,
                warmup_epochs=0,
                loss_fn=loss_fn,
                stop_if_dead_latents_after_first_iter=False,
                wandb_project=None,
                wandb_name=None,
                augment_data=None,
                persist_wandb=True,
            )

            if sae_type == "matryoshka":
                pass
            else:
                sae_trainer = SAETrainer(config=sae_trainer_config)
            history = sae_trainer.train()
            return sae, history
