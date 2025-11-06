import os
import sys
import gc

sys.path.append("..")

from parser import parse_args

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mlp import HookedMLP, HookedCNNAutoencoder
from probes import (
    prepare_shapes_probes_datasets,
    probe_dictionary,
)
from sae import SAE
from utils import (
    CPU_Unpickler,
    OneHotShapeDataset,
    ShapeDataset,
)

device = torch.device("cpu")

args = parse_args()

if args.save_path is None:
    raise ValueError(
        "--save-path is required. Please specify the path to the trained models."
    )

# device = torch.device("cpu")
print(f"Using device: {device}")

AE_LATENT_DIM = 256


def load_models(model_path, ae_arch="mlp"):
    if not os.path.isabs(model_path):
        parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(parent_dir, model_path)

    if ae_arch == "mlp":
        ae = HookedMLP(
            dims=[64 * 64, AE_LATENT_DIM, AE_LATENT_DIM, AE_LATENT_DIM, 64 * 64],
            device=device,
        )
    elif ae_arch == "cnn":
        ae = HookedCNNAutoencoder(latent_dim=AE_LATENT_DIM).to(device)
    else:
        raise ValueError(f"Unsupported architecture: {ae_arch}")

    # Load model files
    sae_model_path = os.path.join(model_path, "model.pt")
    autoencoder_model_path = os.path.join(model_path, "autoencoder.pt")
    M_path = os.path.join(model_path, "transform_matrix.pt")
    config_path = os.path.join(model_path, "config.pkl")

    # Check if files exist
    if not os.path.exists(sae_model_path):
        raise FileNotFoundError(f"SAE model not found at {sae_model_path}")
    if not os.path.exists(autoencoder_model_path):
        raise FileNotFoundError(
            f"Autoencoder model not found at {autoencoder_model_path}"
        )
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")

    # Load models
    sae_model = torch.load(sae_model_path, map_location=device)
    autoencoder_model = torch.load(autoencoder_model_path, map_location=device)

    # Load transform matrix if it exists (for equivariant models)
    M = None
    if os.path.exists(M_path):
        M = torch.load(M_path, map_location=device)

    # Load config
    with open(config_path, "rb") as f:
        config = CPU_Unpickler(f).load()
        config.device = device

    # Initialize and load SAE
    sae = SAE(config=config)
    sae.load_state_dict(sae_model)
    ae.load_state_dict(autoencoder_model)

    return {"sae": sae, "ae": ae, "M": M, "config": config}


dataset = ShapeDataset(num_samples=2_500, seed=42)
onehot_dataset = OneHotShapeDataset(dataset)
dataloader = DataLoader(onehot_dataset, batch_size=128, shuffle=True)

N_SHAPES = 8
N_POS = 4
N_ORIENTATIONS = 4

CANONICAL = False

dataset_dir = "../probe_datasets"
dataset_files = os.listdir(dataset_dir)
dataset_names = sorted(
    list(
        set(
            [
                f.replace("_labels.pt", "").replace("_Ks.pt", "")
                for f in dataset_files
                if f.endswith("_labels.pt") or f.endswith("_Ks.pt")
            ]
        )
    )
)
probe_datasets = [name for name in dataset_names if name != "images"]

# Load models from specified path
print(f"Loading models from {args.save_path}...")
run_dict = load_models(args.save_path, ae_arch=args.ae_architecture)
ae, sae, M = run_dict["ae"], run_dict["sae"], run_dict["M"]
ae.device = device
sae.device = device
ae = ae.to(device)
sae = sae.to(device)
if M is not None:
    M = M.cpu()

probe_list = ["xgboost"]

print("Running probe evaluations...")
full_results = []

print("Loading images...")
images = torch.load(os.path.join(dataset_dir, "images.pt")).cpu()

hook = "ignore" if args.ae_architecture == "cnn" else "fc1"

for K in tqdm(args.probe_trunc_lengths):

    for dset_name in probe_datasets:
        labels = torch.load(os.path.join(dataset_dir, f"{dset_name}_labels.pt")).cpu()
        orders = torch.load(os.path.join(dataset_dir, f"{dset_name}_Ks.pt")).cpu()

        inputs = prepare_shapes_probes_datasets(
            sae,
            ae,
            images,
            labels,
            orders,
            hook,
            K,
            M,
            subset_size=1_000 if args.ae_architecture == "cnn" else 2_500,
            chunk_size=500,
        )

        # Create a mock row dict for compatibility with probe_dictionary
        row_dict = {
            "ae_architecture": args.ae_architecture,
            "hook": hook,
        }

        probe_results = probe_dictionary(
            inputs,
            row_dict,
            hook,
            K,
            probe_list=probe_list,
        )
        probe_results["probe_task"] = dset_name
        probe_results["truncated_recons_mse"] = inputs["truncated_recons_mse"]
        probe_results["untruncated_recons_mse"] = inputs["untruncated_recons_mse"]
        probe_results["model_path"] = args.save_path

        full_results.append(probe_results)

        del inputs, labels, orders

    gc.collect()

probe_df = pd.concat(full_results)

filename = "probe_results.csv"
counter = 1
while os.path.exists(filename):
    base_name, ext = os.path.splitext("probe_results.csv")
    filename = f"{base_name}_{counter}{ext}"
    counter += 1

probe_df.to_csv(filename)
