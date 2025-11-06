from sae import SAE
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Callable, Optional, List, Union


class BaseLoss(nn.Module):
    def __init__(self, params: Dict[str, Any]):
        super(BaseLoss, self).__init__()
        self.params = params

    def forward(
        self,
        sae: SAE,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        z: torch.Tensor,
        progress: float = 0.0,  # progress in training (step / epochs)
        base_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def _get_coeff(self, key: str, progress: float = 0.0) -> float:
        if isinstance(self.params[key], float):
            return self.params[key]
        elif isinstance(self.params[key], Callable):
            return self.params[key](progress)
        else:
            raise TypeError("Coefficient should be int or Callable.")


class SAELoss(BaseLoss):
    def __init__(self, params: Dict[str, Any]):
        super(SAELoss, self).__init__(params)

    def forward(
        self,
        sae: SAE,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        z: torch.Tensor,
        progress: float = 0.0,  # progress in training (step / epochs)
        base_input: Optional[torch.Tensor] = None,
        mask_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        recon_loss = F.mse_loss(x_hat, x)
        l1_loss = torch.mean(torch.abs(z))

        lambda_mse = self._get_coeff("lambda_mse", progress)

        loss = lambda_mse * recon_loss + self.params["lambda_l1"] * l1_loss

        return {"loss": loss, "recon_loss": recon_loss, "l1_loss": l1_loss}


class LatentInvarianceLoss(SAELoss):
    def __init__(
        self,
        params: Dict[str, Any],
        transform: Callable[[torch.Tensor], Dict[str, torch.Tensor]],
    ):
        super(LatentInvarianceLoss, self).__init__(params)
        self.transform = transform

    def forward(
        self,
        sae: SAE,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        z: torch.Tensor,
        progress: float = 0.0,  # progress in training (step / epochs)
        base_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        losses = super().forward(sae, x, x_hat, z)
        hooked = sae.config.model is not None

        if hooked and base_input is not None:
            trans_dict = self.transform(base_input)
            x_trans = trans_dict["input"].view(base_input.size())
        else:
            trans_dict = self.transform(x)
            x_trans = trans_dict["input"].view(x.size())

        sae_enc = sae.encode(x_trans, hooked=hooked)
        x_hat = sae.decode(sae_enc)

        inv_loss = F.mse_loss(x, x_hat)

        losses["inv_loss"] = inv_loss
        lambda_inv = self._get_coeff("lambda_inv", progress)

        losses["loss"] += lambda_inv * inv_loss

        return losses
