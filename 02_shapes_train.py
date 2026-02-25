import sys

sys.path.insert(0, "..")

import copy
import os
import random
from parser import parse_args
from typing import Dict

import torch
import torch.nn.functional as F
from torch.linalg import matrix_power as matpow
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.transforms.functional import rotate
from tqdm import tqdm
import torchvision.models as models

from mlp import HookedCNNAutoencoder, HookedMLP, HookedModel
from sae import (
    EquivariantSAE,
    SAEConfig,
    SAETrainer,
    SAETrainerConfig,
)
from sae_losses import LatentInvarianceLoss, SAELoss
from utils import OneHotShapeDataset, ShapeDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

args = parse_args()

if args.seed > 0:
    torch.manual_seed(args.seed)
    random.seed(args.seed)

image_height = 224 if args.ae_architecture == "vit" else 64
hook = "fc1" if args.ae_architecture == "mlp" else "ignore"
model_name = f"{args.train_setup}_{args.sae_loss_type}_{args.ae_architecture}_{args.sae_topk}_{args.sae_latent_dim}"

dataset = ShapeDataset(
    num_samples=args.n_samples, seed=args.seed, image_size=image_height
)
onehot_dataset = OneHotShapeDataset(dataset)

# Train/test split (80/20)
train_size = int(0.8 * len(onehot_dataset))
test_size = len(onehot_dataset) - train_size
train_dataset, test_dataset = random_split(onehot_dataset, [train_size, test_size])

trainloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
testloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)


def input_transform(x: torch.Tensor, k: int) -> torch.Tensor:
    "rotates a batch of images with a fixed angle"
    angle = k * 90
    return rotate(x, angle)


# -- TRAIN AUTOENCODER

ae_input_dim = 784 if args.dataset == "mnist" else 4096

# Define model save path based on seed and architecture
models_dir = "./models"

ae_model_name = f"ae_{args.ae_architecture}_seed{args.seed}_latent{args.ae_latent_dim}_aug{args.ae_augment}.pt"
ae_model_path = os.path.join(models_dir, ae_model_name)

# Initialize autoencoder architecture
if args.ae_architecture == "mlp":
    ae = HookedMLP(
        dims=[
            ae_input_dim,
            args.ae_latent_dim,
            args.ae_latent_dim,
            args.ae_latent_dim,
            ae_input_dim,
        ],
        device=device,
    )
elif args.ae_architecture == "vit":
    vit = models.vit_b_16(weights="DEFAULT").to(device)
    ae = HookedModel(vit)
elif args.ae_architecture == "cnn":
    ae = HookedCNNAutoencoder(latent_dim=args.ae_latent_dim).to(device)

# Check if model already exists
if args.ae_architecture in ["mlp", "cnn"]:
    print("Using pretrained AE so skipping AE training")
    if os.path.exists(ae_model_path):
        print(f"Loading existing autoencoder from {ae_model_path}")
        ae.load_state_dict(torch.load(ae_model_path, map_location=device))
        ae.to(device)
    else:
        print(f"Training autoencoder from scratch (will save to {ae_model_path})")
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
                    x = torch.stack(
                        [rotate(x[i], float(k_i * 90)) for i, k_i in enumerate(k)]
                    )
                ae_optim.zero_grad()
                reconstruction = ae(
                    x if args.ae_architecture != "vit" else x.repeat(1, 3, 1, 1)
                )
                # TODO what is the output dimension for the vit?
                loss = criterion(reconstruction.flatten(), x.flatten())
                loss.backward()
                ae_optim.step()
                epoch_loss += loss.item() / x.size(0)
            losses.append(epoch_loss)

        # Save the trained autoencoder
        torch.save(ae.state_dict(), ae_model_path)
        print(f"Autoencoder training complete. Model saved to {ae_model_path}")


# -- SETUP SAE

AUGMENT_SAE_TRAINING = (
    "normal" in args.train_setup and "equivariant" not in args.train_setup
)


def sae_data_aug(x):
    # Vectorized per-sample rotation using torch.rot90
    # Group samples by rotation angle to avoid Python loop
    k = torch.randint(0, args.orbit_size, (x.size(0),), device=device)
    result = torch.empty_like(x)
    for angle_idx in range(args.orbit_size):
        mask = k == angle_idx
        if mask.any():
            # torch.rot90 is faster than torchvision rotate for 90° multiples
            result[mask] = torch.rot90(x[mask], k=angle_idx, dims=[-2, -1])
    return result


@torch.no_grad()
def collect_acts(base_inputs, base_labels, ae):
    """Collect SAE activations from base inputs and return combined dataloader."""
    sae_acts = []
    for i in range(0, len(base_inputs), args.batch_size):
        batch_x = base_inputs[i : i + args.batch_size].to(device)
        z, _ = ae.hooked_forward(batch_x, hook=hook)
        sae_acts.append(z.cpu())
    sae_acts = torch.cat(sae_acts)

    return DataLoader(
        TensorDataset(base_inputs, base_labels, sae_acts),
        batch_size=args.batch_size,
        shuffle=True,
    )


if AUGMENT_SAE_TRAINING:
    # Collect augmented data
    aug_data = []
    for k in range(args.orbit_size):
        aug_data += [(input_transform(x, k), y) for x, y in trainloader]

    base_inputs = torch.cat([x for x, y in aug_data])
    base_labels = torch.cat([y for x, y in aug_data])
    EPOCHS = int(args.epochs / args.orbit_size)
else:
    # Collect base data
    base_inputs = torch.cat([x for x, _ in trainloader])
    base_labels = torch.cat([y for _, y in trainloader])
    EPOCHS = args.epochs

# Collect activations and create combined dataloader
combined_trainloader = collect_acts(base_inputs, base_labels, ae)


def batch_invariance_transform(x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """L(x, D(E(Rx)))"""
    # Vectorized per-sample rotation - assign random rotation to each element
    k = torch.randint(0, args.orbit_size, (x.size(0),), device=x.device)
    rotated_x = torch.empty_like(x)
    for angle_idx in range(args.orbit_size):
        mask = k == angle_idx
        if mask.any():
            rotated_x[mask] = torch.rot90(x[mask], k=angle_idx, dims=[-2, -1])

    return {
        "input": rotated_x,
        "latent_transform": torch.eye(args.sae_latent_dim, device=device),
        "target": x,
    }


sae_config = SAEConfig(
    input_dim=args.ae_latent_dim,
    latent_dim=args.sae_latent_dim,
    tied_weights=args.sae_tied_weights,
    constraint_decoder_unit_norm=args.sae_unit_decoder,
    activation=args.sae_activation,
    topk=args.sae_topk,
    device=device,
    model=ae,
    hook=hook,
    encoder_type=args.sae_enc_type,
    hidden_dim=args.sae_hidden_dim,
    encoder_activation=args.sae_enc_activation,
    use_pre_encoder_bias=args.pre_encoder_bias,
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
        loss_type=args.sae_loss_type,
    )

sae = EquivariantSAE(sae_config)

if "equivariant" in args.train_setup:
    print("Training M...")
    M, M_losses = sae.train_transform_matrix(
        trainloader,
        input_transform,
        args.orbit_size,
        hook=hook,
        epochs=args.M_epochs,
        train_on_all_k=args.M_train_on_all_k,
        print_eval=True,
        optim_method=args.M_optim_method,
    )

sae_trainer_config = SAETrainerConfig(
    sae=sae,
    trainloader=combined_trainloader,
    learning_rate=args.learning_rate,
    epochs=EPOCHS,
    warmup_epochs=args.warmup_epochs,
    loss_fn=loss_fn,
    stop_if_dead_latents_after_first_iter=args.sae_stop_at_dead_latents,
    augment_data=sae_data_aug if AUGMENT_SAE_TRAINING else None,
)

sae_trainer = SAETrainer(config=sae_trainer_config)

print("Training SAE...")
history = sae_trainer.train()


print("Evaluating...")
max_eval = 32
with torch.no_grad():
    for k in range(args.orbit_size + 1):
        orbit_loss = 0.0
        for i, (image, label) in enumerate(testloader):
            if i >= max_eval:
                break
            image = image.to(device)
            ae_latent, _ = ae.hooked_forward(input_transform(image, k), hook=hook)
            sae_recons, _ = sae.forward(ae_latent)
            if args.train_setup == "equivariant":
                sae_recons = sae_recons @ torch.linalg.matrix_power(M, k)
            orbit_loss += F.mse_loss(ae_latent.flatten(), sae_recons.flatten()).item()

    if args.ae_architecture in ["mlp", "cnn"]:
        for k in range(args.orbit_size):
            orbit_orig_loss, orbit_rep_loss = 0.0, 0.0
            for i, (image, label) in enumerate(testloader):
                if i >= max_eval:
                    break
                image = image.to(device)
                equiv_sae = copy.deepcopy(sae)
                x = rotate(image, k * 90)
                _, orig_recons = ae.hooked_forward(x, hook=hook)

                if args.train_setup == "equivariant":
                    rep_recons = ae.sae_forward(
                        x, equiv_sae, hook, transform=matpow(M, k)
                    )
                else:
                    rep_recons = ae.sae_forward(x, sae, hook)
                orbit_orig_loss += F.mse_loss(x.flatten(), orig_recons.flatten()).item()
                orbit_rep_loss += F.mse_loss(x.flatten(), rep_recons.flatten()).item()

    if args.save_path is not None:
        save_path = args.save_path
        base_save_path = save_path
        os.makedirs(f"{save_path}/{model_name}", exist_ok=True)
        sae.save(f"{save_path}/{model_name}/model.pt")
        # Autoencoder already saved to models directory
        if args.train_setup == "equivariant":
            torch.save(M, f"{save_path}/{model_name}/M.pt")
