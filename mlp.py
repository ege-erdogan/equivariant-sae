from collections import OrderedDict
from typing import Optional, Tuple, Union
from sae import SAE

import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": torch.nn.ReLU(),
    "sigmoid": torch.nn.Sigmoid(),
}


class HookedMLP(torch.nn.Module):
    def __init__(
        self,
        dims: list[int],
        activation="relu",
        device=None,
    ):
        super(HookedMLP, self).__init__()
        self.device = device

        # Create layers dictionary with named components
        layers_dict = OrderedDict()
        for i in range(len(dims) - 1):
            # Add linear layer with name fc{i}
            layers_dict[f"fc{i}"] = torch.nn.Linear(dims[i], dims[i + 1])

            # Add activation except after the final layer
            if i < len(dims) - 2:
                layers_dict[f"act{i}"] = (
                    torch.nn.SiLU() if activation == "relu" else torch.nn.Sigmoid()
                )

        # Create sequential model with named layers
        self.layers = torch.nn.Sequential(layers_dict)

        # Move model to device
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        x = x.flatten(start_dim=1)
        x = self.layers(x)
        return x

    def sae_forward(
        self,
        x: torch.Tensor,
        sae: SAE,
        hook: str,
        transform: Optional[torch.Tensor] = None,
        sae_in_transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x.to(self.device)
        x = x.flatten(start_dim=1)
        for name, layer in self.layers.named_children():
            if name != hook:
                x = layer(x)
            else:
                sae_in = (
                    layer(x)
                    if sae_in_transform is None
                    else layer(x) @ sae_in_transform
                )
                x = sae(sae_in)[0]
                if transform is not None:
                    x = x @ transform
        return x

    def hooked_forward(
        self, x: torch.Tensor, hook: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Do a forward pass through the model returning the final output as well as the output of the hook layer.

        Args:
            x (torch.Tensor): input
            hook (str): hooked layer

        Returns:
            tuple[torch.Tensor, torch.Tensor]: the intermediate activation and the final model output
        """
        x = x.to(self.device)
        x = x.flatten(start_dim=1)
        hooked_out = torch.Tensor()
        for name, layer in self.layers.named_children():
            x = layer(x)
            if name == hook:
                hooked_out = x.detach()
        return hooked_out, x

    def save(self, filepath: str) -> None:
        """Save the model state to a file."""
        torch.save(self.state_dict(), filepath)


class HookedCNNAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 32, input_dim: int = 64):
        super(HookedCNNAutoencoder, self).__init__()

        # Calculate dimensions after conv layers
        dim_after_conv1 = input_dim // 2  # stride=2
        dim_after_conv2 = dim_after_conv1 // 2  # stride=2
        final_kernel_size = dim_after_conv2

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, latent_dim, final_kernel_size),
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 32, final_kernel_size),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def sae_forward(
        self,
        x: torch.Tensor,
        sae: SAE,
        hook: str,
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = self.encode(x)
        z = z.view(z.size(0), -1)
        z_recons, _ = sae.forward(z)
        if transform is not None:
            z_recons = z_recons @ transform
        z_recons = z_recons.unsqueeze(dim=-1).unsqueeze(dim=-1)
        x_recons = self.decode(z_recons)
        return x_recons

    def hooked_forward(
        self, x: torch.Tensor, hook: Optional[str] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.forward(x, return_latent=True)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) != 1:
            x = x.unsqueeze(dim=1)
        x = self.encoder(x)
        # x = self.flatten(x)
        # x = self.fc_encode(x)
        return x

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # x = self.fc_decode(z)
        # x = self.unflatten(x)
        x = self.decoder(z)
        return x

    def forward(
        self, x: torch.Tensor, return_latent: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        z = self.encode(x)
        reconstruction = self.decode(z)
        if return_latent:
            return z.view(z.size(0), -1), reconstruction
        return reconstruction
