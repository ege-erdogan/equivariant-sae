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
        cached_rotated_acts: Optional[torch.Tensor] = None,  # unused in base class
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
        update_decoder_on_invariance: bool = False,
        loss_type: str = "original",
    ):
        super(LatentInvarianceLoss, self).__init__(params)
        self.transform = transform
        self.update_decoder_on_invariance = update_decoder_on_invariance
        self.loss_type = loss_type

    def forward(
        self,
        sae: SAE,
        x: torch.Tensor,  # sae_in (on canonical input)
        x_hat: torch.Tensor,  # sae_out (on canonical output)
        z: torch.Tensor,
        progress: float = 0.0,  # progress in training (step / epochs)
        base_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        hooked = sae.config.model is not None

        _zero = torch.zeros(1, device=x.device, dtype=x.dtype)
        losses = {
            "loss": _zero.clone(),
            "recon_loss": _zero.clone(),
            "l1_loss": _zero.clone(),
        }

        if hooked and base_input is not None:
            trans_dict = self.transform(base_input)
            x_trans = trans_dict["input"]
        else:
            trans_dict = self.transform(x)
            x_trans = trans_dict["input"].view(x.size())

        enc_Rx = sae.encode(x_trans, hooked=hooked)

        if self.loss_type == "canonical":
            # L(x, D(E(Rx)))
            dec_enc_Rx = sae.decode(enc_Rx)
            recon_loss = F.mse_loss(dec_enc_Rx, x)
            losses["loss"] += recon_loss
        elif self.loss_type == "latent_inv" and base_input is not None:
            # L(x, D(E(x))) + L(E(x), E(Rx))
            enc_x = z
            dec_enc_x = sae.decode(enc_x)
            dec_enc_Rx = sae.decode(enc_Rx)
            inv_loss = F.mse_loss(enc_Rx, enc_x)
            recon_loss = F.mse_loss(dec_enc_x, x)
            losses["inv_loss"] = inv_loss
            losses["loss"] += recon_loss + inv_loss
        elif self.loss_type == "output_inv" and base_input is not None:
            # L(x, D(E(x))) + L(D(E(x)), D(E(Rx)))
            enc_x = z

            dec_enc_x = sae.decode(enc_x)
            dec_enc_Rx = sae.decode(enc_Rx)
            inv_loss = F.mse_loss(dec_enc_Rx, dec_enc_x)
            recon_loss = F.mse_loss(dec_enc_x, x)
            losses["inv_loss"] = inv_loss
            losses["loss"] += recon_loss + inv_loss
        else:
            raise ValueError("Loss type not recognized or base input not given")

        return losses


