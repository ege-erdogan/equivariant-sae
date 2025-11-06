import sys

sys.path.append("..")

import os
import random
from parser import parse_args
from typing import Dict

import torch
from torch.utils.data import DataLoader
from torchvision.transforms.functional import rotate
from tqdm import tqdm

from mlp import HookedCNNAutoencoder, HookedMLP
from sae import (
    EquivariantSAE,
    SAEConfig,
    SAETrainer,
    SAETrainerConfig,
)
from sae_losses import LatentInvarianceLoss, SAELoss
from utils import OneHotShapeDataset, ShapeDataset

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
print(f"Using device: {device}")

args = parse_args()

if args.save_path is None:
    raise ValueError("--save-path is required")

if args.seed > 0:
    torch.manual_seed(args.seed)
    random.seed(args.seed)

dataset = ShapeDataset(num_samples=args.n_samples, seed=args.seed)
onehot_dataset = OneHotShapeDataset(dataset)
trainloader = DataLoader(onehot_dataset, batch_size=args.batch_size, shuffle=True)

AE_INPUT_DIM = 4_096

SAE_LATENT_DIM = (
    args.ae_latent_dim * args.sae_expansion * args.orbit_size
    if args.train_setup == "normal-wide"
    else args.ae_latent_dim * args.sae_expansion
)

AUGMENT_SAE_TRAINING = (
    "normal" in args.train_setup and "equivariant" not in args.train_setup
)


def input_transform(x: torch.Tensor, k: int) -> torch.Tensor:
    "rotates a batch of images with a fixed angle"
    angle = k * 90
    return rotate(x, angle)


# -- TRAIN AUTOENCODER


if args.ae_architecture == "mlp":
    ae = HookedMLP(
        dims=[
            AE_INPUT_DIM,
            args.ae_latent_dim,
            args.ae_latent_dim,
            args.ae_latent_dim,
            AE_INPUT_DIM,
        ],
        device=device,
    )
elif args.ae_architecture == "cnn":
    ae = HookedCNNAutoencoder(latent_dim=args.ae_latent_dim).to(device)

ae_optim = torch.optim.Adam(ae.parameters(), lr=1e-3)

num_epochs = args.ae_epochs
criterion = torch.nn.MSELoss()
losses = []

for epoch in tqdm(range(num_epochs)):
    epoch_loss = 0.0
    for batch in trainloader:
        x = batch[0].to(device)
        if args.ae_augment:
            k = torch.randint(0, args.orbit_size, (x.size(0),), device=device)
            x = torch.stack([rotate(x[i], float(k_i * 90)) for i, k_i in enumerate(k)])
        ae_optim.zero_grad()
        reconstruction = ae(x)
        loss = criterion(reconstruction.flatten(), x.flatten())
        loss.backward()
        ae_optim.step()
        epoch_loss += loss.item() / x.size(0)
    losses.append(epoch_loss)

# -- SETUP SAE


def batch_invariance_transform(x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """L(x, D(E(Rx)))"""
    orbits = []
    k = torch.randint(0, args.orbit_size, (1,)).item()
    angle = k * 90
    rotated_x = torch.stack([rotate(img, angle) for img in x])
    orbits.append(rotated_x)
    return {
        "input": torch.stack(orbits, dim=1),
        "latent_transform": torch.eye(SAE_LATENT_DIM, device=device),
        "target": x,
    }


def sae_data_aug(x):
    k = torch.randint(0, args.orbit_size, (x.size(0),), device=device)
    x = torch.stack([rotate(x[i], float(90 * k_i)) for i, k_i in enumerate(k)])
    return x


hook = "ignore" if args.ae_architecture == "cnn" else args.hook

sae_config = SAEConfig(
    input_dim=args.ae_latent_dim,
    latent_dim=SAE_LATENT_DIM,
    tied_weights=args.sae_tied_weights,
    activation=args.sae_activation,
    topk=args.sae_topk,
    device=device,
    model=ae,
    hook=args.hook,
    encoder_type=args.sae_enc_type,
    nonlinear_dec=args.sae_dec_nonlinear,
    hidden_dim=args.sae_hidden_dim,
    encoder_activation=args.sae_enc_activation,
)

if "normal" in args.train_setup:
    loss_fn = SAELoss(
        {
            "lambda_mse": args.lambda_mse,
            "lambda_l1": args.lambda_l1,
        }
    )
else:
    loss_fn = LatentInvarianceLoss(
        {
            "lambda_mse": args.lambda_mse,
            "lambda_l1": args.lambda_l1,
            "lambda_inv": args.lambda_sym,
        },
        transform=batch_invariance_transform,
    )


sae = EquivariantSAE(sae_config)

if "equivariant" in args.train_setup:
    M, M_losses = sae.train_transform_matrix(
        trainloader,
        input_transform,
        args.orbit_size,
        hook=args.hook,
        epochs=args.M_epochs,
        train_on_all_k=args.M_train_on_all_k,
        print_eval=True,
    )

    if args.M_project_after_optim:
        M = sae._project_transform_matrix(M, args.orbit_size)

sae_trainer_config = SAETrainerConfig(
    sae=sae,
    trainloader=trainloader,
    learning_rate=args.learning_rate,
    epochs=args.epochs,
    warmup_epochs=args.warmup_epochs,
    loss_fn=loss_fn,
    stop_if_dead_latents_after_first_iter=args.sae_stop_at_dead_latents,
    augment_data=sae_data_aug if AUGMENT_SAE_TRAINING else None,
)

sae_trainer = SAETrainer(config=sae_trainer_config)

history = sae_trainer.train()

# Save models
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.isabs(args.save_path):
    save_path = args.save_path
else:
    save_path = os.path.join(parent_dir, args.save_path)

base_save_path = save_path
count = 1
while os.path.exists(save_path):
    save_path = f"{base_save_path}_{count}"
    count += 1

os.makedirs(save_path, exist_ok=True)
sae.save(f"{save_path}/model.pt")
torch.save(ae.state_dict(), f"{save_path}/autoencoder.pt")
if args.train_setup == "equivariant":
    torch.save(M, f"{save_path}/transform_matrix.pt")

print(f"Models saved to: {save_path}")
