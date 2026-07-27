import torch
import torch.nn as nn
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import r2_score
from typing import Tuple, Dict
from tqdm.notebook import trange

import copy
import scipy.stats
import pickle
import torch.nn.functional as F
import torch.optim as optim
from dataclasses import dataclass, asdict
from typing import List, Optional, Any, Callable
import numpy as np
from tqdm import trange
from torch.linalg import matrix_power as matpow
from log import TrainLogger
from utils import append_dict_lists, mutual_coherence


class ResidualEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, latent_dim)
        # Residual connection from the output of fc1 (after activation)
        self.shortcut = (
            nn.Linear(hidden_dim, latent_dim)
            if hidden_dim != latent_dim
            else nn.Identity()
        )

    def forward(self, x):
        out1 = self.fc1(x)
        activated = self.relu(out1)
        out2 = self.fc2(activated)
        return out2 + self.shortcut(activated)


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
    constraint_decoder_unit_norm: bool = False
    # Activation type - one of: "relu", "topk", "jumprelu"
    activation: str = "relu"
    # Sparsity control parameters
    topk: Optional[int] = None  # If activation="topk", specify k value
    jump_size: Optional[float] = None  # If activation="jumprelu", specify jump size
    # Other parameters
    decoder_bias_init: float = 0.0
    equivariance_coefficient: float = 0.0
    equivariance_ratio: float = 1.0

    encoder_type: str = "linear"
    encoder_activation: str = "relu"
    hidden_dim: int = 64

    normalize_inputs: bool = False
    use_pre_encoder_bias: bool = False

    mp_threshold: float = 0.5

    def __post_init__(self):
        # Validate activation selection
        valid_activations = [
            "relu",
            "topk",
            "batchtopk",
            "jumprelu",
            "group_topk",
        ]
        if self.activation not in valid_activations:
            raise ValueError(f"Activation must be one of: {valid_activations}")

        # Validate parameters for selected activation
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
        self.decoder = nn.Linear(config.latent_dim, config.input_dim).to(config.device)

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

        if self.config.encoder_type == "residual":
            self.encoder = ResidualEncoder(
                config.input_dim, self.config.hidden_dim, config.latent_dim
            )
        elif self.config.encoder_type == "nonlinear":
            self.encoder = nn.Sequential(
                nn.Linear(config.input_dim, self.config.hidden_dim),
                (nn.SiLU() if self.config.encoder_activation == "silu" else nn.ReLU()),
                nn.Linear(self.config.hidden_dim, config.latent_dim),
            )
        else:
            self.encoder = nn.Linear(config.input_dim, config.latent_dim)

        # Initialize pre-encoder bias (tied to decoder bias)
        if self.config.use_pre_encoder_bias:
            self.pre_encoder_bias = self.decoder.decoder.bias
        else:
            self.pre_encoder_bias = None

        self.to(config.device)
        self.device = config.device

    def _get_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the configured activation function to the input tensor"""
        if self.config.activation == "topk" and self.config.topk is not None:
            # Apply TopK activation using kthvalue for O(n) instead of O(n log k)
            k = min(self.config.topk, x.shape[1])
            # kthvalue finds k-th smallest, so we want (n - k + 1)-th smallest = k-th largest
            kth_smallest_idx = x.shape[1] - k + 1
            kth_values, _ = torch.kthvalue(x, kth_smallest_idx, dim=1, keepdim=True)
            mask = x >= kth_values
            return x * mask.float()
        elif self.config.activation == "batchtopk" and self.config.topk is not None:
            x_flat = x.view(-1)
            k = min(self.config.topk, x_flat.numel())
            # kthvalue for flattened tensor
            kth_smallest_idx = x_flat.numel() - k + 1
            kth_value, _ = torch.kthvalue(x_flat, kth_smallest_idx)
            mask = x >= kth_value
            return x * mask.float()
        elif self.config.activation == "jumprelu" and self.config.jump_size is not None:
            # Apply JumpReLU
            activated = F.relu(x)
            mask = (activated > 0).float()
            return activated + (self.config.jump_size * mask)
        else:
            # Apply standard ReLU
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

        # Subtract pre-encoder bias (decoder bias) before encoding
        if self.config.use_pre_encoder_bias and self.pre_encoder_bias is not None:
            sae_in = sae_in - self.pre_encoder_bias

        z = self.encoder(sae_in)

        # Apply activation
        z_activated = self._get_activation(z)

        return z_activated

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to reconstruction"""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the autoencoder"""
        z = self.encode(x)

        # Store for later analysis
        self.latest_activations = z.detach()

        # Decode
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

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, filepath: str) -> None:
        """Save the SAE model state to a file."""
        torch.save(self.state_dict(), filepath)
        config_save_path = filepath.replace("model.pt", "config.pkl")
        with open(config_save_path, "wb") as f:
            # Create a copy of config without the model attribute to avoid pickle issues
            config_dict = asdict(self.config)
            config_dict.pop("model", None)
            pickle.dump(config_dict, f)

    @classmethod
    def load(
        cls,
        filepath: str,
        device: Optional[torch.device] = None,
        model: Optional[nn.Module] = None,
    ) -> "SAE":
        config_filepath = filepath.replace("model.pt", "config.pkl")
        with open(config_filepath, "rb") as f:
            config_dict = pickle.load(f)

        # Recreate SAEConfig from dict, setting model to None if not provided
        config_dict["model"] = model
        config = SAEConfig(**config_dict)

        sae = cls(config)

        state_dict = torch.load(filepath, map_location=device)
        sae.load_state_dict(state_dict)
        if device:
            sae.to(device)
        elif config.device:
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

    def transform_decoder(self, M: torch.Tensor, k: int) -> SAE:
        selfc = copy.deepcopy(self)
        selfc.decoder.decoder.weight.copy_(matpow(M, k) @ selfc.decoder.decoder.weight)
        selfc.decoder.decoder.bias.copy_(matpow(M, k) @ selfc.decoder.decoder.bias)
        return selfc

    def _group_rep(self, M: torch.Tensor, k: int, Q: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute the representation matrix for group element k.
        C4: M^k
        D4: k<4 -> M^k, k>=4 -> M^(k-4) @ Q
        """
        if k < 4:
            return torch.linalg.matrix_power(M, k)
        else:
            return torch.linalg.matrix_power(M, k - 4) @ Q

    def eval_transform_matrix(
        self,
        M: torch.Tensor,
        dataloader: torch.utils.data.DataLoader,
        input_transform: Callable[[torch.Tensor, int], torch.Tensor],
        orbit_size: int,
        hook: str,
        print_eval: bool = False,
        Q: Optional[torch.Tensor] = None,
        sym_group: str = "C4",
    ) -> Tuple[float, float, float, float]:
        """
        Evaluate the learned transformation matrix M (and Q for D4).

        Returns:
            Tuple of (spearman_corr, pearson_corr, r_squared, mse_avg)
        """
        n_group = 8 if sym_group == "D4" else 4
        with torch.no_grad():
            all_true, all_pred = [], []
            batch = next(iter(dataloader))
            sample_batch = (
                batch[0].to(self.config.device)
                if isinstance(batch, tuple) or isinstance(batch, list)
                else batch.to(self.config.device)
            )

            act_orig, _ = self.config.model.hooked_forward(sample_batch, hook=hook)
            for k in range(1, n_group):
                x_trans = input_transform(sample_batch, k)
                act_trans_true, _ = self.config.model.hooked_forward(x_trans, hook=hook)
                if act_orig.dim() > 2:
                    act_orig = act_orig.view(-1, M.size(0))
                    act_trans_true = act_trans_true.view(-1, M.size(0))

                act_trans_pred = act_orig @ self._group_rep(M, k, Q)
                all_true.append(act_trans_true.flatten().cpu().numpy())
                all_pred.append(act_trans_pred.flatten().cpu().numpy())
            all_true = np.concatenate(all_true)
            all_pred = np.concatenate(all_pred)
            spearman_corr, _ = scipy.stats.spearmanr(all_true, all_pred)
            pearson_corr, _ = scipy.stats.pearsonr(all_true, all_pred)
            # R-squared (coefficient of determination)
            ss_res = np.sum((all_true - all_pred) ** 2)
            ss_tot = np.sum((all_true - np.mean(all_true)) ** 2)
            r_squared = 1.0 - ss_res / ss_tot if ss_tot != 0 else float("nan")
            mse_avg = np.mean((all_true - all_pred) ** 2)

            if print_eval:
                print(f"Spearman r: {spearman_corr}")
                print(f"Pearson r: {pearson_corr}")
                print(f"R^2: {r_squared}")
                print(f"Average MSE: {mse_avg:.5f}")

        return spearman_corr, pearson_corr, r_squared, mse_avg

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
        optim_method: str = "lbfgs",
        learning_rate: float = 1e-3,
        algebraic_loss: bool = False,
        sym_group: str = "C4",
    ) -> Tuple[torch.Tensor, ...]:
        M = torch.eye(
            self.config.input_dim, device=self.config.device, requires_grad=True
        )
        params = [M]

        Q = None
        if sym_group == "D4":
            Q = torch.eye(
                self.config.input_dim, device=self.config.device, requires_grad=True
            )
            params.append(Q)

        n_group = 8 if sym_group == "D4" else 4

        if optim_method == "lbfgs":
            M_optim = torch.optim.LBFGS(params, lr=1, max_iter=10)
        elif optim_method == "adam":
            M_optim = torch.optim.Adam(params, lr=learning_rate)
        else:
            raise NotImplementedError(f"{optim_method} not valid.")
        mse = torch.nn.MSELoss()

        def closure():
            loss = 0
            for batch in dataloader:
                x = batch[0].to(self.config.device)
                M_optim.zero_grad()
                k = (
                    torch.randint(
                        1, n_group, (1,), device=self.config.device
                    ).item()
                    if train_on_all_k
                    else 1
                )
                act, _ = self.config.model.hooked_forward(x, hook=hook)  # type: ignore
                act_trans, _ = self.config.model.hooked_forward(
                    input_transform(x, k), hook=hook  # type: ignore
                )
                loss += mse(act_trans, act @ self._group_rep(M, k, Q))
            loss.backward()  # type: ignore
            return loss

        losses = []
        pbar = trange(epochs) if progress_bar else range(epochs)
        for epoch in pbar:
            if optim_method == "lbfgs":
                epoch_loss = M_optim.step(closure)
            elif optim_method == "adam":
                epoch_loss = 0
                for batch in dataloader:
                    x = (
                        batch[0].to(self.config.device)
                        if isinstance(batch, tuple) or isinstance(batch, list)
                        else batch.to(self.config.device)
                    )
                    M_optim.zero_grad()
                    k = (
                        torch.randint(1, n_group, (1,), device=self.config.device).item()
                        if train_on_all_k
                        else 1
                    )
                    act, _ = self.config.model.hooked_forward(x, hook=hook)  # type: ignore
                    act_trans, _ = self.config.model.hooked_forward(
                        input_transform(x, int(k)), hook=hook
                    )  # type: ignore

                    if act.dim() > 2:
                        act = act.view(-1, M.size(0))
                        act_trans = act_trans.view(-1, M.size(0))

                    loss = mse(act_trans, act @ self._group_rep(M, k, Q))

                    if algebraic_loss:
                        loss += mse(
                            torch.linalg.matrix_power(M, 4),
                            torch.eye(self.config.input_dim, device=self.config.device),
                        )

                        loss += mse(
                            torch.linalg.matrix_power(M, 3),
                            torch.linalg.inv(M),
                        )

                        if sym_group == "D4":
                            # Q^2 = I (reflection is involution)
                            loss += mse(
                                torch.linalg.matrix_power(Q, 2),
                                torch.eye(self.config.input_dim, device=self.config.device),
                            )

                    epoch_loss += loss.detach().cpu()
                    loss.backward()
                    M_optim.step()  # type: ignore
            losses.append(epoch_loss / len(dataloader))
            if progress_bar:
                pbar.set_description(f"Loss: {losses[-1]:.5f}")  # type: ignore

        spearman_corr, pearson_corr, r_squared, mse_avg = self.eval_transform_matrix(
            M, dataloader, input_transform, orbit_size, hook, print_eval, Q=Q, sym_group=sym_group
        )

        if sym_group == "D4":
            return M, Q, [losses, spearman_corr, pearson_corr]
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
    wandb_project: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_config: Optional[Dict[str, Any]] = None
    persist_wandb: bool = False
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
        self.use_wandb = self.config.wandb_project is not None

        # Initialize wandb if requested
        if self.use_wandb:
            try:
                import wandb

                if not wandb.run:
                    if self.config.wandb_project:
                        if self.config.wandb_config is None:
                            wandb_config = asdict(self.config.sae.config)
                            wandb_config["learning_rate"] = self.config.learning_rate
                            wandb_config["optimizer"] = self.config.optimizer_type
                            # wandb_config["epochs"] = self.config.epochs

                        # Initialize wandb with the provided project, name, and config
                        wandb.init(
                            project=self.config.wandb_project,
                            name=self.config.wandb_name,
                            config=wandb_config,
                        )
                        self.wandb_initialized_here = True
                    else:
                        raise ImportError(
                            "To initialize wandb, you must provide a wandb_project name"
                        )
                self.wandb = wandb
            except ImportError as e:
                print(f"Warning: Could not initialize wandb. Error: {e}")
                self.use_wandb = False
            self.logger = TrainLogger(wandb=self.wandb)
        else:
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

    def train_step(
        self, x: torch.Tensor, z: torch.Tensor, step: int
    ) -> Dict[str, float]:
        """Train for one step"""
        losses = dict()
        self.config.sae.train()

        self.optimizer.zero_grad()
        sae_out, sae_latent = self.config.sae(z)

        progress = step / self.config.epochs
        loss_dict = self.config.loss_fn(
            self.config.sae,
            z,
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

        if self.config.sae.config.constraint_decoder_unit_norm:
            self.config.sae.normalize_decoder_weights()

        for k, v in loss_dict.items():
            losses[k] = losses.setdefault(k, 0.0) + v.item()

        return losses

    @torch.no_grad()
    def _reinit_decoder_vectors(self, mask: torch.Tensor):
        decoder_weight = self.config.sae.decoder.decoder.weight.data
        decoder_bias = self.config.sae.decoder.decoder.bias
        nn.init.xavier_uniform(decoder_weight[:, mask])

    def train(self) -> Dict[str, List[float]]:
        """Train for specified number of epochs"""
        history = dict()

        pbar = trange(self.config.epochs, desc="Epochs")
        for epoch in pbar:
            epoch_losses = dict()
            for batch in self.config.trainloader:
                if len(batch[0].shape) > 0:
                    x = batch[0].to(self.device)
                    z = batch[0]
                if len(batch) >= 2:
                    z = (
                        batch[1].to(self.device)
                        if len(batch) > 1
                        else batch[0].to(self.device)
                    )
                if len(batch) == 3:
                    x = batch[0].to(self.device)
                    z = batch[2].to(self.device)
                x = x.to(self.device)
                z = z.to(self.device)

                train_losses = self.train_step(x, z, step=epoch)
                append_dict_lists(epoch_losses, train_losses)

            for k, v in epoch_losses.items():
                history.setdefault(k, []).append(np.mean(v) if len(v) > 0 else 0.0)

            stats = self.config.sae.get_feature_stats()

            pbar.set_description(
                f"Epochs [loss: {history['loss'][-1]:.5f}, mse: {history['recon_loss'][-1]:.5f}, l1: {history['l1_loss'][-1]:.5f}, dead: {stats['dead_features']}]"
            )

            if self.use_wandb and hasattr(self, "wandb"):
                log_dict = dict()
                for key, val in history.items():
                    log_dict[f"train/{key}"] = val[-1]

                if stats:
                    dead_pct = (stats["dead_features"] / stats["total_features"]) * 100

                    log_dict.update(
                        {
                            "features/dead_count": stats["dead_features"],
                            "features/dead_percent": dead_pct,
                            "features/mean_activation": float(
                                torch.mean(stats["mean_activation"]).item()
                            ),
                            "features/mean_fraction_active": float(
                                torch.mean(stats["fraction_active"]).item()
                            ),
                        }
                    )

                self.wandb.log(log_dict)

        if self.use_wandb and not self.config.persist_wandb:
            self.wandb.finish()

        return history


class TopKSAE(nn.Module):
    def __init__(
        self,
        topk: int,
        input_dim: int,
        latent_dim: int,
        enc_hidden_dim: int,
        use_pre_encoder_bias: bool,
        constrain_unit_decoder: bool,
        device: torch.device,
    ):
        super().__init__()
        self.topk = topk
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.enc_hidden_dim = enc_hidden_dim
        self.use_pre_encoder_bias = use_pre_encoder_bias
        self.constrain_unit_decoder = constrain_unit_decoder
        self.device = device

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, enc_hidden_dim),
            nn.ReLU(),
            nn.Linear(enc_hidden_dim, latent_dim),
        )

        self.decoder = nn.Linear(latent_dim, input_dim)

        self.to(device)

    @property
    def pre_encoder_bias(self):
        return self.decoder.bias if self.use_pre_encoder_bias else None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_encoder_bias is not None:
            x = x - self.pre_encoder_bias

        z = self.encoder(x)

        # TopK activation
        k = min(self.topk, z.shape[-1])
        _, topk_indices = torch.topk(z, k, dim=-1)
        mask = torch.zeros_like(z)
        mask.scatter_(-1, topk_indices, 1.0)
        z = z * mask

        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    @torch.no_grad()
    def normalize_decoder_weights(self):
        weight = self.decoder.weight
        weight_t = weight.t()
        norm = weight_t.norm(p=2, dim=0, keepdim=True)
        normalized_weight_t = weight_t / norm.clamp(min=1e-8)
        self.decoder.weight.copy_(normalized_weight_t.t())

    def save(self, filepath: str):
        torch.save(self.state_dict(), filepath)

    @classmethod
    def load(
        cls,
        filepath: str,
        topk: int,
        input_dim: int,
        latent_dim: int,
        enc_hidden_dim: int,
        use_pre_encoder_bias: bool,
        constrain_unit_decoder: bool,
        device: torch.device,
    ):
        sae = cls(
            topk,
            input_dim,
            latent_dim,
            enc_hidden_dim,
            use_pre_encoder_bias,
            constrain_unit_decoder,
            device,
        )
        sae.load_state_dict(torch.load(filepath, map_location=device))
        return sae

    def _compute_loss(self, loss_type: str, x: torch.Tensor) -> torch.Tensor:
        pass

    def train_sae(
        self,
        trainloader,
        base_model,
        loss_type: str,
        hook: int,
        epochs: int,
        lr: float,
    ):
        """Train the SAE using activations from base_model at the specified hook.

        Args:
            trainloader: DataLoader providing input batches
            base_model: The model to extract activations from (will be wrapped with NNsight)
            hook: Layer path string like "stages.1" to extract activations from
            epochs: Number of training epochs
            lr: Learning rate for Adam optimizer
        """
        self.train()
        history = {"loss": []}
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        pbar = trange(epochs, desc="Training SAE")
        for epoch in pbar:
            epoch_loss = 0.0

            for batch in trainloader:
                x = (
                    batch[0].to(self.device)
                    if isinstance(batch, (tuple, list))
                    else batch.to(self.device)
                )
                batch_size = x.size(0)

                # acts = self.activation_catcher.catch_activations(x, hook)
                optimizer.zero_grad()
                if loss_type == "mse":
                    # sae_in = x.reshape(0, -1, 3)
                    sae_in = x.reshape(-1, self.input_dim)
                    sae_out, z = self.forward(sae_in)
                    loss = F.mse_loss(sae_out, sae_in)
                else:
                    n_rot = x.size(1)  # orbit size from data shape [B, n_group, ...]
                    rot_idx = torch.randint(0, n_rot, (batch_size,))
                    canonical = torch.zeros(batch_size).int()

                    # angles = torch.randint(0, 4, (x.size(0),)) * 90
                    # x_rot = torch.stack(
                    #     [rotate(img, a.item()) for img, a in zip(x, angles)]
                    # )
                    idx = torch.arange(x.size(0)).int()
                    acts_rot = x[idx, rot_idx].reshape(-1, self.input_dim)
                    acts = x[idx, canonical].reshape(-1, self.input_dim)

                    # acts_rot = self.activation_catcher.catch_activations(x_rot, hook)
                    enc_Rx = self.encode(acts_rot)

                    if loss_type == "original":
                        dec_enc_Rx = self.decode(enc_Rx)
                        loss = F.mse_loss(dec_enc_Rx, acts)
                    elif loss_type == "latent_inv":
                        enc_x = self.encode(acts)
                        dec_enc_x = self.decode(enc_x)
                        dec_enc_Rx = self.decode(enc_Rx)
                        loss = F.mse_loss(dec_enc_x, acts) + F.mse_loss(enc_x, enc_Rx)
                    elif loss_type == "e2e_inv":
                        enc_x = self.encode(acts)
                        dec_enc_x = self.decode(enc_x)
                        dec_enc_Rx = self.decode(enc_Rx)
                        loss = F.mse_loss(dec_enc_x, acts) + F.mse_loss(
                            dec_enc_x, dec_enc_Rx
                        )

                loss.backward()
                optimizer.step()

                if self.constrain_unit_decoder:
                    self.normalize_decoder_weights()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(trainloader)
            history["loss"].append(avg_loss)
            pbar.set_description(f"Training SAE [loss: {avg_loss:.5f}]")

        return history

    @staticmethod
    def _group_rep(M, k, Q=None):
        if k < 4:
            return matpow(M, k)
        else:
            return matpow(M, k - 4) @ Q

    def train_M(self, trainloader, epochs, lr, orbit_size, hook: int, sym_group: str = "C4"):
        M = torch.eye(self.input_dim, device=self.device, requires_grad=True)
        params = [M]
        Q = None
        if sym_group == "D4":
            Q = torch.eye(self.input_dim, device=self.device, requires_grad=True)
            params.append(Q)

        n_group = 8 if sym_group == "D4" else 4
        optimizer = torch.optim.Adam(params, lr=lr)

        pbar = trange(epochs)
        for epoch in pbar:
            epoch_loss = 0.0
            for x, _ in trainloader:
                x = x.to(self.device)
                k = torch.randint(1, n_group, (1,), device=self.device).item()
                idx = torch.arange(x.size(0)).int()

                batch_size = x.size(0)
                rot_idx = torch.ones(batch_size).int() * k
                canonical = torch.zeros(batch_size).int()

                acts_rot = x[idx, rot_idx].reshape(-1, self.input_dim)
                acts = x[idx, canonical].reshape(-1, self.input_dim)

                optimizer.zero_grad()

                acts_rot_pred = acts @ self._group_rep(M, k, Q)
                loss = F.mse_loss(acts_rot, acts_rot_pred)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            pbar.set_description(f"Loss:  {epoch_loss / len(trainloader)}")

        if sym_group == "D4":
            return M, Q
        return M

    @torch.no_grad()
    def eval_M(
        self,
        M: torch.Tensor,
        trainloader,
        testloader,
        hook: int,
        orbit_size: int = 4,
        n_batches: int = 8,
        Q: torch.Tensor = None,
        sym_group: str = "C4",
    ) -> Dict[str, float]:
        n_group = 8 if sym_group == "D4" else 4
        results = {}
        for name, loader in [("train", trainloader), ("test", testloader)]:
            all_true, all_pred = [], []
            for i, (x, _) in enumerate(loader):
                if i >= n_batches:
                    break

                x = x.to(self.device)
                idx = torch.arange(x.size(0)).int()
                batch_size = x.size(0)
                canonical = torch.zeros(batch_size).int()
                acts = x[idx, canonical].reshape(-1, self.input_dim)

                for k in range(1, n_group):
                    rot_idx = torch.ones(batch_size).int() * k
                    acts_rot = x[idx, rot_idx].reshape(-1, self.input_dim)

                    acts_rot_pred = acts @ self._group_rep(M, k, Q)
                    all_true.append(acts_rot.cpu().flatten())
                    all_pred.append(acts_rot_pred.cpu().flatten())

            true = torch.cat(all_true).numpy()
            pred = torch.cat(all_pred).numpy()

            results[f"M_{name}_mse"] = float(np.mean((true - pred) ** 2))
            results[f"M_{name}_r2"] = r2_score(true, pred)
            results[f"M_{name}_spearman"], _ = spearmanr(true, pred)
            results[f"M_{name}_pearson"], _ = pearsonr(true, pred)

        return results

    @torch.no_grad()
    def eval_sae(
        self,
        trainloader,
        testloader,
        hook: int,
        orbit_size: int = 4,
        transform_output: bool = False,
        n_batches: int = 32,
        augmented: bool = False,
    ) -> Dict[str, float]:
        eval_metrics = dict()
        for k in range(orbit_size):
            train_mse, test_mse = 0.0, 0.0
            train_count, test_count = 0, 0
            for i, (x, y) in enumerate(trainloader):
                if i >= n_batches:
                    break
                x = x.to(self.device)

                idx = torch.arange(x.size(0)).int()
                batch_size = x.size(0)
                canonical = torch.zeros(batch_size).int()
                acts = x[idx, canonical].reshape(-1, self.input_dim)

                rot_idx = torch.ones(batch_size).int() * k
                acts_rot = x[idx, rot_idx].reshape(-1, self.input_dim)

                sae_out, _ = self.forward(acts_rot)
                if transform_output:
                    sae_out = sae_out @ matpow(self.M, k)
                train_mse += F.mse_loss(sae_out, acts_rot)
                train_count += 1
            for i, (x, y) in enumerate(testloader):
                if i >= n_batches:
                    break
                x = x.to(self.device)

                idx = torch.arange(x.size(0)).int()
                batch_size = x.size(0)
                canonical = torch.zeros(batch_size).int()
                acts = x[idx, canonical].reshape(-1, self.input_dim)

                rot_idx = torch.ones(batch_size).int() * k
                acts_rot = x[idx, rot_idx].reshape(-1, self.input_dim)

                sae_out, _ = self.forward(acts_rot)
                if transform_output:
                    sae_out = sae_out @ matpow(self.M, k)

                test_mse += F.mse_loss(sae_out, acts_rot)
                test_count += 1
            eval_metrics[f"train_mse_{k}"] = train_mse / train_count
            eval_metrics[f"test_mse_{k}"] = test_mse / test_count

        dict_vectors = self.decoder.weight.T
        mc_results = mutual_coherence(dict_vectors)
        eval_metrics["dict_MC_max"] = mc_results["max"]
        eval_metrics["dict_MC_avg"] = mc_results["avg"]
        return eval_metrics
