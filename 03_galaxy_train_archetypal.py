import sys

sys.path.insert(0, "..")

import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from overcomplete.sae import MLPEncoder, RATopKSAE, train_sae
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms.functional import rotate
from parser import parse_args
from utils import mutual_coherence
from utils import load_gz2, load_galaxy_mnist
from nnsight import NNsight
import timm
from sae import ZooBotActivationCatcher

device_str = "cuda" if torch.cuda.is_available() else "mps"
device = torch.device(device_str)
print(f"Using device: {device}")

args = parse_args()

AUGMENT_SAE = "normal" in args.train_setup
EPOCHS = int(args.epochs / args.orbit_size) if AUGMENT_SAE else args.epochs

if args.seed > 0:
    torch.manual_seed(args.seed)
    random.seed(args.seed)

model_name = f"{args.train_setup}_{args.sae_loss_type}_{args.sae_topk}_{args.input_dim * args.sae_expansion}"

data_path = "./data"
train_data = torch.load(
    os.path.join(data_path, f"20_rotation_dataset_hook{args.hook}_train.pt")
)
test_data = torch.load(
    os.path.join(data_path, f"20_rotation_dataset_hook{args.hook}_test.pt")
)

base_trainloader = DataLoader(
    TensorDataset(train_data["activations"], train_data["labels"]),
    batch_size=args.batch_size,
    shuffle=True,
)

base_testloader = DataLoader(
    TensorDataset(test_data["activations"], test_data["labels"]),
    batch_size=args.batch_size,
    shuffle=False,
)

# -- SETUP SAE

AUGMENT_SAE_TRAINING = True

hook = int(args.hook)

acts = train_data["activations"].reshape(-1, 160)
test_acts = test_data["activations"].reshape(-1, 160)

print("Computing KMeans clusters...")
kmeans = KMeans(n_clusters=args.n_arch_clusters, random_state=0)
kmeans.fit(acts)

centroids = kmeans.cluster_centers_
print("Done.")

sae_latent_dim = args.input_dim * args.sae_expansion

if "wide" in args.train_setup:
    sae_latent_dim *= args.orbit_size

if args.sae_enc_type == "nonlinear":
    nonlinear_encoder = MLPEncoder(
        input_shape=args.input_dim,
        n_components=sae_latent_dim,
        hidden_dim=args.sae_hidden_dim,
        norm_layer=nn.Identity,
        output_activation=nn.Identity,  # don't do relu before topk
        nb_blocks=2,
    ).to(device)

sae = RATopKSAE(
    input_shape=args.input_dim,
    nb_concepts=sae_latent_dim,
    top_k=args.sae_topk,
    points=torch.tensor(centroids).float().to(device),
    delta=0.2,
    device=device,
    encoder_module=nonlinear_encoder,
)

sae_trainloader = DataLoader(
    TensorDataset(acts), batch_size=args.batch_size, shuffle=True
)

sae_testloader = DataLoader(
    TensorDataset(test_acts), batch_size=args.batch_size, shuffle=True
)

optimizer = torch.optim.Adam(sae.parameters(), lr=args.learning_rate)


def criterion(x, x_hat, pre_codes, codes, dictionary):
    loss = (x - x_hat).square().mean()
    return loss


logs = train_sae(
    sae, sae_trainloader, criterion, optimizer, nb_epochs=args.epochs, device=device_str
)
dict_vectors = sae.dictionary.get_dictionary()

mc_results = mutual_coherence(dict_vectors)
print(f"Dictionary MC max: {mc_results['max']}, avg: {mc_results['avg']}")

with torch.no_grad():
    eval_metrics = dict()
    n_batches = 8
    for k in range(args.orbit_size):
        train_mse, test_mse = 0.0, 0.0
        train_count, test_count = 0, 0
        for i, (x, y) in enumerate(base_trainloader):
            if i >= n_batches:
                break
            x = x.to(device)

            idx = torch.arange(x.size(0)).int()
            batch_size = x.size(0)
            canonical = torch.zeros(batch_size).int()
            acts = x[idx, canonical].reshape(-1, args.input_dim)

            rot_idx = torch.ones(batch_size).int() * k
            acts_rot = x[idx, rot_idx].reshape(-1, args.input_dim)

            _, _, acts_hat = sae.forward(acts_rot)
            train_mse += F.mse_loss(acts_rot, acts_hat).item()
            train_count += 1
        for i, (x, y) in enumerate(base_testloader):
            if i >= n_batches:
                break
            x = x.to(device)

            idx = torch.arange(x.size(0)).int()
            batch_size = x.size(0)
            canonical = torch.zeros(batch_size).int()
            acts = x[idx, canonical].reshape(-1, args.input_dim)

            rot_idx = torch.ones(batch_size).int() * k
            acts_rot = x[idx, rot_idx].reshape(-1, args.input_dim)

            _, _, acts_hat = sae.forward(acts_rot)
            test_mse += F.mse_loss(acts_rot, acts_hat).item()
            test_count += 1
        eval_metrics[f"train_mse_{k}"] = train_mse / train_count
        eval_metrics[f"test_mse_{k}"] = test_mse / test_count

    print(f"Eval metrics: {eval_metrics}")

    if args.save_path is not None:
        save_path = args.save_path
        os.makedirs(f"{save_path}/{model_name}", exist_ok=True)
        torch.save(sae.state_dict(), f"{save_path}/{model_name}/model.pt")
