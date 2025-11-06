import torch
import scipy.stats
import pickle
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any, Callable
import numpy as np
from tqdm import trange
from torch.linalg import matrix_power as matpow
from log import TrainLogger

from utils import append_dict_lists


class JumpReLU(nn.Module):
    """
    ReLU but adds a jump at the threshold.

    Args:
        jump_size (float): Size of the jump at zero (minimum non-zero activation)
    """

    def __init__(self, jump_size: float):
        super().__init__()
        self.jump_size = jump_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ReLU with threshold
        activated = F.relu(x)

        # Create a mask where activations are positive
        mask = (activated > 0).float()

        # Add jump to all positive activations
        result = activated + (self.jump_size * mask)

        return result


@dataclass
class SAEConfig:
    """Configuration for Sparse Autoencoder"""

    input_dim: int
    latent_dim: int
    model: nn.Module
    hook: str
    device: torch.device
    tied_weights: bool = False

    activation: str = "relu"
    topk: Optional[int] = None  # If activation="topk", specify k value
    jump_size: Optional[float] = None  # If activation="jumprelu", specify jump size

    decoder_bias_init: float = 0.0
    equivariance_coefficient: float = 0.0
    equivariance_ratio: float = 1.0

    encoder_type: str = "linear"
    encoder_activation: str = "relu"
    nonlinear_dec: bool = False
    hidden_dim: int = 64

    normalize_inputs: bool = False

    def __post_init__(self):
        if self.activation not in ["relu", "topk", "jumprelu", "group_topk"]:
            raise ValueError(
                "Activation must be one of: 'relu', 'topk', 'jumprelu', 'group_topk"
            )

        if "topk" in self.activation and self.topk is None:
            raise ValueError("Must specify 'topk' value when using topk activation")

        if self.activation == "jumprelu" and self.jump_size is None:
            raise ValueError(
                "Must specify 'jump_size' value when using jumprelu activation"
            )


class SAEDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.nonlinear_dec:
            self.decoder = nn.Sequential(
                nn.Linear(config.latent_dim, self.config.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.config.hidden_dim, config.input_dim),
            )
        else:
            self.decoder = nn.Linear(config.latent_dim, config.input_dim).to(
                config.device
            )

    def forward(self, z, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is not None:
            active_weights = self.decoder.weight[:, mask]
            return F.linear(z[:, mask], active_weights, self.decoder.bias)
        else:
            return self.decoder(z)

    def tie_weights(self, encoder: nn.Module):
        self.decoder.weight = nn.Parameter(encoder.weight.t())


class SAE(nn.Module):
    def __init__(self, config: SAEConfig):  # type: ignore
        super().__init__()
        self.config = config
        self.latest_activations = None
        self.latest_reconstructions = None

        self.decoder = SAEDecoder(config)

        if self.config.encoder_type == "nonlinear":
            self.encoder = nn.Sequential(
                nn.Linear(config.input_dim, self.config.hidden_dim),
                (nn.SiLU() if self.config.encoder_activation == "silu" else nn.ReLU()),
                nn.Linear(self.config.hidden_dim, config.latent_dim),
            )
        else:
            self.encoder = nn.Linear(config.input_dim, config.latent_dim)
            # if config.tied_weights:
            #     self.decoder.tie_weights(self.encoder)

        self.to(config.device)
        self.device = config.device

    def _get_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the configured activation function to the input tensor"""
        if self.config.activation == "topk" and self.config.topk is not None:
            k = min(self.config.topk, x.shape[1])
            top_values, _ = torch.topk(x, k=k, dim=1)
            kth_values = top_values[:, -1].unsqueeze(1)
            mask = x >= kth_values
            return x * mask.float()
        elif self.config.activation == "jumprelu" and self.config.jump_size is not None:
            activated = F.relu(x)
            mask = (activated > 0).float()
            return activated + (self.config.jump_size * mask)
        else:
            return F.relu(x)

    def encode(
        self,
        x: torch.Tensor,
        hooked=False,
        sae_in_transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode input to latent representation"""
        # Forward pass through encoder
        if self.config.normalize_inputs:
            x = F.normalize(x, p=2, dim=1)

        sae_in = (
            self.config.model.hooked_forward(x, hook=self.config.hook)[0]
            if hooked
            else x
        )

        if sae_in_transform is not None:
            sae_in = sae_in @ sae_in_transform

        z = self.encoder(sae_in)
        z_activated = self._get_activation(z)

        return z_activated

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to reconstruction"""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the autoencoder"""
        z = self.encode(x)
        self.latest_activations = z.detach()
        x_hat = self.decode(z)
        self.latest_reconstructions = x_hat.detach()

        return x_hat, z

    def normalize_decoder_weights(self):
        with torch.no_grad():
            weight = self.decoder.decoder.weight
            weight_t = weight.t()
            norm = weight_t.norm(p=2, dim=0, keepdim=True)
            normalized_weight_t = weight_t / norm.clamp(min=1e-8)
            self.decoder.decoder.weight.copy_(normalized_weight_t.t())

    def get_feature_stats(self) -> Dict[str, Any]:
        """Calculate statistics of feature activations"""
        if self.latest_activations is None:
            return {}

        z = self.latest_activations

        # Calculate feature statistics
        mean_act = torch.mean(z, dim=0)
        nonzero = (
            (z > 0).float().mean(dim=0)
        )  # Fraction of inputs where feature is active

        return {
            "mean_activation": mean_act,
            "fraction_active": nonzero,
            "dead_features": (nonzero == 0).sum().item(),
            "total_features": z.shape[1],
        }

    def get_feature_acts(
        self, dataloader: torch.utils.data.DataLoader
    ) -> tuple[torch.Tensor, torch.Tensor]:
        all_latents, all_y = [], []
        for x, y in dataloader:
            x, y = x.to(self.config.device), y.to(self.config.device)
            act, model_out = self.config.model.hooked_forward(x, hook=self.config.hook)
            sae_latents = self.encode(act).detach()
            all_latents.append(sae_latents)
            all_y.append(y)
        return torch.cat(all_latents), torch.cat(all_y)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, filepath: str) -> None:
        """Save the SAE model state to a file."""
        torch.save(self.state_dict(), filepath)
        config_save_path = filepath.replace("model.pt", "config.pkl")
        with open(config_save_path, "wb") as f:
            pickle.dump(self.config, f)

    @classmethod
    def load(cls, filepath: str, device: Optional[torch.device] = None) -> "SAE":
        config_filepath = filepath.replace("model.pt", "config.pkl")
        with open(config_filepath, "rb") as f:
            config = pickle.load(f)

        sae = cls(config)

        state_dict = torch.load(filepath, map_location=device)
        sae.load_state_dict(state_dict)
        sae.to(config.device)

        return sae


class EquivariantSAE(SAE):
    def __init__(self, config: SAEConfig):
        super().__init__(config)

    def _project_transform_matrix(self, M: torch.Tensor, k: int) -> torch.Tensor:
        evals, evecs = torch.linalg.eig(M)
        roots = torch.exp(2j * torch.pi * torch.arange(k) / k)
        new_evals = torch.stack(
            [roots[torch.argmin(torch.abs(ev - roots))] for ev in evals]
        )
        M_proj = (evecs @ torch.diag(new_evals) @ evecs.inverse()).real
        return M_proj.detach().requires_grad_(True)

    def train_transform_matrix(
        self,
        dataloader: torch.utils.data.DataLoader,
        input_transform: Callable[[torch.Tensor, int], torch.Tensor],
        orbit_size: int,
        epochs: int,
        hook: str,
        train_on_all_k: bool = True,
        progress_bar: bool = True,
        print_eval: bool = False,
    ) -> Tuple[torch.Tensor, List]:
        M = torch.eye(
            self.config.input_dim, device=self.config.device, requires_grad=True
        )
        M_optim = torch.optim.Adam([M], lr=1e-3)
        mse = torch.nn.MSELoss()

        losses = []
        pbar = trange(epochs) if progress_bar else range(epochs)
        for _ in pbar:
            epoch_loss = 0
            for batch in dataloader:
                x = batch[0].to(self.config.device)
                M_optim.zero_grad()
                k = (
                    torch.randint(
                        1, orbit_size + 1, (1,), device=self.config.device
                    ).item()
                    if train_on_all_k
                    else 1
                )
                act, _ = self.config.model.hooked_forward(x, hook=hook)  # type: ignore
                act_trans, _ = self.config.model.hooked_forward(
                    input_transform(x, int(k)), hook=hook
                )  # type: ignore

                act = act.view(-1, M.size(0))
                act_trans = act_trans.view(-1, M.size(0))

                loss = mse(act_trans, act @ torch.linalg.matrix_power(M, k))
                epoch_loss += loss.detach().cpu()
                loss.backward()
                M_optim.step()  # type: ignore
            losses.append(epoch_loss / len(dataloader))
            if progress_bar:
                pbar.set_description(f"Loss: {losses[-1]:.5f}")  # type: ignore

        with torch.no_grad():
            all_true, all_pred = [], []
            sample_batch = next(iter(dataloader))[0][:100].to(self.config.device)
            act_orig, _ = self.config.model.hooked_forward(sample_batch, hook=hook)
            for i, k in enumerate(range(1, orbit_size + 1)):
                x_trans = input_transform(sample_batch, k)
                act_trans_true, _ = self.config.model.hooked_forward(x_trans, hook=hook)
                act_orig = act_orig.view(-1, M.size(0))
                act_trans_pred = act_orig @ torch.linalg.matrix_power(M, k)
                all_true.append(act_trans_true.flatten().cpu().numpy())
                all_pred.append(act_trans_pred.flatten().cpu().numpy())
            all_true = np.concatenate(all_true)
            all_pred = np.concatenate(all_pred)
            spearman_corr, _ = scipy.stats.spearmanr(all_true, all_pred)
            pearson_corr, _ = scipy.stats.pearsonr(all_true, all_pred)
            mse_avg = np.mean((all_true - all_pred) ** 2)

            if print_eval:
                print(f"Spearman r: {spearman_corr}")
                print(f"Pearson r: {pearson_corr}")
                print(f"Average MSE: {mse_avg:.5f}")

        return M, [losses, spearman_corr, pearson_corr]


@dataclass
class SAETrainerConfig:
    """Configuration for an SAE Trainer"""

    sae: SAE
    trainloader: torch.utils.data.DataLoader
    loss_fn: Optional[nn.Module]
    learning_rate: float = 1e-3
    optimizer_type: str = "adam"
    epochs: int = 10
    warmup_epochs: int = 0
    eval_freq: int = 1
    optimizer_params: Optional[Dict[str, Any]] = None
    stop_if_dead_latents_after_first_iter: bool = False
    max_norm: Optional[float] = None
    normalize_inputs: bool = False
    augment_data: Optional[Callable[[torch.Tensor], torch.Tensor]] = None


class SAETrainer:
    """Trainer for Sparse Autoencoder"""

    def __init__(
        self,
        config: SAETrainerConfig,
    ):
        self.config = config
        self.model = self.config.sae.config.model
        self.hook = self.config.sae.config.hook
        self.device = self.config.sae.device
        self.logger = TrainLogger()

        # Set default optimizer parameters if not provided
        if self.config.optimizer_params is None:
            optimizer_params = {}

        # Create the optimizer based on the specified type
        if self.config.optimizer_type.lower() == "adam":
            self.optimizer = optim.Adam(
                self.config.sae.parameters(),
                lr=self.config.learning_rate,
                **optimizer_params,
            )
        elif self.config.optimizer_type.lower() == "sgd":
            self.optimizer = optim.SGD(
                self.config.sae.parameters(),
                lr=self.config.learning_rate,
                **optimizer_params,
            )
        elif self.config.optimizer_type.lower() == "adamw":
            self.optimizer = optim.AdamW(
                self.config.sae.parameters(),
                lr=self.config.learning_rate,
                **optimizer_params,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer type: {self.config.optimizer_type}"
            )

        if self.config.warmup_epochs > 0:

            def lambda_lr(epoch):
                if epoch < self.config.warmup_epochs:
                    return epoch / self.config.warmup_epochs
                else:
                    return 1.0

            self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lambda_lr)
        else:
            self.scheduler = None

        self.train_losses = []
        self.val_losses = []

    def _get_sae_in(self, x: torch.Tensor) -> torch.Tensor:
        if self.model is not None:
            sae_in, _ = self.model.hooked_forward(x, hook=self.hook)
            if self.config.normalize_inputs:
                sae_in = F.normalize(sae_in, p=2, dim=1)
            return sae_in
        else:
            return x

    def train_step(self, x: torch.Tensor, step: int) -> Dict[str, float]:
        """Train for one step"""
        losses = dict()
        self.config.sae.train()

        if self.config.augment_data is not None:
            x = self.config.augment_data(x)

        sae_in = self._get_sae_in(x)

        self.optimizer.zero_grad()
        sae_out, sae_latent = self.config.sae(sae_in)

        progress = step / self.config.epochs
        loss_dict = self.config.loss_fn(
            self.config.sae,
            sae_in,
            sae_out,
            sae_latent,
            progress,
            base_input=x,
        )

        loss_dict["loss"].backward()

        if self.config.max_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.config.sae.parameters(), self.config.max_norm
            )

        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        for k, v in loss_dict.items():
            losses[k] = losses.setdefault(k, 0.0) + v.item()

        return losses

    def train(self) -> Dict[str, List[float]]:
        """Train for specified number of epochs"""
        history = dict()

        pbar = trange(self.config.epochs, desc="Epochs")
        for epoch in pbar:
            epoch_losses = dict()
            for data in self.config.trainloader:
                x = data[0].to(self.device)

                train_losses = self.train_step(x, step=epoch)
                append_dict_lists(epoch_losses, train_losses)

            for k, v in epoch_losses.items():
                history.setdefault(k, []).append(np.mean(v) if len(v) > 0 else 0.0)

            stats = self.config.sae.get_feature_stats()

            pbar.set_description(
                f"Epochs [loss: {history['loss'][-1]:.5f}, mse: {history['recon_loss'][-1]:.5f}, l1: {history['l1_loss'][-1]:.5f}, dead: {stats['dead_features']}]"
            )

        return history
