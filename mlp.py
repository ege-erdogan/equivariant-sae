# from collections import OrderedDict
from typing import Optional, Tuple, Union, OrderedDict
from sae import SAE
from torchvision.models.vision_transformer import VisionTransformer as ViT
from torchvision.models.convnext import ConvNeXt
from torch_geometric.nn import GATv2Conv
import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": torch.nn.ReLU(),
    "sigmoid": torch.nn.Sigmoid(),
}


class GATAutoencoder(nn.Module):
    def __init__(self, in_channels=14, hidden_channels=128, num_layers=3, heads=4):
        super().__init__()

        # Encoder: embed to higher dimension
        self.encoder_embed = nn.Linear(in_channels, hidden_channels)

        # GAT layers for processing
        self.gat_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.gat_layers.append(
                GATv2Conv(
                    hidden_channels, hidden_channels // heads, heads=heads, concat=True
                )
            )

        # Decoder: project back to original feature space
        self.decoder = nn.Linear(hidden_channels, in_channels)

    def forward(self, batch, hook: int = -1):
        # Encoder: expand features
        x = torch.cat([batch.x, batch.pos], dim=1)
        x = self.encoder_embed(x)
        x = torch.relu(x)

        # Process with GAT layers
        hooked_out = None
        for layer_idx, gat_layer in enumerate(self.gat_layers):
            x = gat_layer(x, batch.edge_index)
            x = torch.relu(x)
            if layer_idx == hook:
                hooked_out = x

        # Decoder: reconstruct original features
        x_recon = self.decoder(x)

        return hooked_out, x_recon

    def hooked_forward(self, x, hook: int = -1):
        return self.forward(x, hook)

    def sae_forward(self, batch, sae, hook, transform=None):
        x = torch.cat([batch.x, batch.pos], dim=1)
        x = self.encoder_embed(x)
        x = torch.relu(x)

        # Process with GAT layers
        for layer_idx, gat_layer in enumerate(self.gat_layers):
            x = gat_layer(x, batch.edge_index)
            x = torch.relu(x)
            if layer_idx == hook:
                x = sae.forward(x)[0]
                if transform is not None:
                    x = x @ transform

        # Decoder: reconstruct original features
        x_recon = self.decoder(x)

        return x_recon


class HookedModel(nn.Module):
    def __init__(
        self,
        model,
        hooked_out_transform=lambda x: x,
        hooked_out_transform_inv=lambda x: x,
    ):
        super().__init__()
        self.model = model
        self.activations = {}
        self.hooks = {}
        self.hooked_out_transform = hooked_out_transform
        self.hooked_out_transform_inv = hooked_out_transform_inv

    def register_hooks(self):
        def get_activation(name):
            def hook(module, input, output):
                self.activations[name] = output

            return hook

        for name, module in self.model.named_modules():
            if name:  # Skip empty names
                self.hooks[name] = module.register_forward_hook(get_activation(name))

    def remove_hooks(self):
        for hook in self.hooks.values():
            hook.remove()
        self.hooks.clear()

    def hooked_forward(self, x, hook) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        self.activations.clear()
        self.register_hooks()
        if isinstance(self.model, ViT) or isinstance(self.model, ConvNeXt):
            x = x.repeat(1, 3, 1, 1)
        if hook == "ignore":
            return self.model(x), None

        try:
            _ = self.model(x)
            hooked_out = self.activations.get(hook, None)
            hooked_out = self.hooked_out_transform(hooked_out)
            return hooked_out, None
        finally:
            self.remove_hooks()

    def forward(self, x):
        return self.model(x)

    def save(self, filepath: str) -> None:
        """Save the underlying model state to a file."""
        torch.save(self.model.state_dict(), filepath)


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
        sae,
        hook: str,
        transform: Optional[torch.Tensor] = None,
        sae_in_transform: Optional[torch.Tensor] = None,
        archetypal: bool = False,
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
                if archetypal:
                    _, _, x = sae.forward(sae_in)
                else:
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


class HookedToyOutputModel(HookedMLP):
    def __init__(self, dims: list[int], activation: str = "relu", device=None):
        super().__init__(dims, activation, device)

        layers_dict = OrderedDict()
        layers_dict["fc0"] = torch.nn.Linear(dims[0], dims[1], bias=False)
        layers_dict["act0"] = torch.nn.ReLU()
        layers_dict["fc1"] = torch.nn.Linear(dims[1], dims[2], bias=True)
        layers_dict["fc1"].weight = torch.nn.Parameter(layers_dict["fc0"].weight.t())

        self.layers = torch.nn.Sequential(layers_dict)
        self.to(self.device)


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
        sae,
        hook: str,
        transform: Optional[torch.Tensor] = None,
        archetypal: bool = False,
    ) -> torch.Tensor:
        z = self.encode(x)
        z = z.view(z.size(0), -1)
        if archetypal:
            _, _, z_recons = sae.forward(z)
        else:
            z_recons = sae(z)[0]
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
