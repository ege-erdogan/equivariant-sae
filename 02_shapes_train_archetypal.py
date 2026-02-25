import sys

sys.path.insert(0, "..")

import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from overcomplete.sae import MLPEncoder, RATopKSAE, train_sae
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.transforms.functional import rotate
from tqdm import tqdm

from mlp import HookedCNNAutoencoder, HookedMLP, HookedModel
from parser import parse_args
from utils import OneHotShapeDataset, ShapeDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")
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
train_size = int(0.8 * len(onehot_dataset))
test_size = len(onehot_dataset) - train_size
train_dataset, test_dataset = random_split(onehot_dataset, [train_size, test_size])

trainloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
testloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)


def input_transform(x: torch.Tensor, k: int) -> torch.Tensor:
    "rotates a batch of images with a fixed angle"
    angle = k * 90
    return rotate(x, angle)


aug_data = []
for k in range(args.orbit_size):
    aug_data += [(input_transform(x, k), y) for x, y in trainloader]

aug_trainloader = DataLoader(
    torch.utils.data.TensorDataset(
        torch.cat([x for x, y in aug_data]), torch.cat([y for x, y in aug_data])
    ),
    batch_size=args.batch_size,
    shuffle=True,
)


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
                loss = criterion(reconstruction.flatten(), x.flatten())
                loss.backward()
                ae_optim.step()
                epoch_loss += loss.item() / x.size(0)
            losses.append(epoch_loss)

        # Save the trained autoencoder
        torch.save(ae.state_dict(), ae_model_path)
        print(f"Autoencoder training complete. Model saved to {ae_model_path}")

# -- SETUP SAE

AUGMENT_SAE_TRAINING = True

hook = "ignore" if args.ae_architecture == "cnn" else hook

with torch.no_grad():
    acts = []
    for x in aug_trainloader:
        x = x[0].to(device)
        z, _ = ae.hooked_forward(x, hook=hook)
        acts.append(z)

    acts = torch.cat(acts).detach().cpu()

kmeans = KMeans(n_clusters=args.n_arch_clusters, random_state=0)
kmeans.fit(acts)

centroids = kmeans.cluster_centers_

if args.sae_enc_type == "nonlinear":
    nonlinear_encoder = MLPEncoder(
        input_shape=args.ae_latent_dim,
        n_components=args.sae_latent_dim,
        hidden_dim=args.sae_hidden_dim,
        norm_layer=nn.Identity,
        output_activation=nn.Identity,  # don't do relu before topk
        nb_blocks=2,
    ).to(device)

sae = RATopKSAE(
    input_shape=args.ae_latent_dim,
    nb_concepts=args.sae_latent_dim,
    top_k=args.sae_topk,
    points=torch.tensor(centroids).float().to(device),
    delta=0.2,
    device=device,
    encoder_module=nonlinear_encoder if args.sae_enc_type == "nonlinear" else "linear",
)

sae_trainloader = DataLoader(
    TensorDataset(acts), batch_size=args.batch_size, shuffle=True
)

optimizer = torch.optim.Adam(sae.parameters(), lr=args.learning_rate)


def criterion(x, x_hat, pre_codes, codes, dictionary):
    loss = (x - x_hat).square().mean()
    return loss


logs = train_sae(
    sae, sae_trainloader, criterion, optimizer, nb_epochs=args.epochs, device="cpu"
)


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
            _, _, sae_recons = sae.forward(ae_latent)
            orbit_loss += F.mse_loss(ae_latent.flatten(), sae_recons.flatten()).item()

    if args.ae_architecture in ["mlp", "cnn"]:
        for k in range(args.orbit_size):
            orbit_orig_loss, orbit_rep_loss = 0.0, 0.0
            for i, (image, label) in enumerate(testloader):
                if i >= max_eval:
                    break
                image = image.to(device)
                x = rotate(image, k * 90)
                _, orig_recons = ae.hooked_forward(x, hook=hook)

                rep_recons = ae.sae_forward(x, sae, hook, archetypal=True)
                orbit_orig_loss += F.mse_loss(x.flatten(), orig_recons.flatten()).item()
                orbit_rep_loss += F.mse_loss(x.flatten(), rep_recons.flatten()).item()

    if args.save_path is not None:
        save_path = args.save_path
        base_save_path = save_path
        os.makedirs(f"{save_path}/{model_name}", exist_ok=True)

        torch.save(sae.state_dict(), f"{save_path}/{model_name}/model.pt")
