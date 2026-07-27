import os
import sys
import gc

sys.path.insert(0, "..")

from itertools import product
from parser import parse_args

import pandas as pd
import torch.nn as nn
import torch
from tqdm import tqdm

from mlp import HookedMLP, HookedCNNAutoencoder, HookedModel
import torchvision.models as models
from overcomplete.sae import RATopKSAE, MLPEncoder
from probes import (
    prepare_shapes_probes_datasets,
    probe_dictionary,
)
from sae import SAE, SAEConfig
from utils import CPU_Unpickler
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

device = torch.device("cpu")

args = parse_args()

hook = "fc1" if args.ae_architecture == "mlp" else "ignore"

print(f"Using device: {device}")

AE_LATENT_DIM = 256 if args.ae_architecture != "vit" else 1_000


def load_models(name, ae_arch="mlp", seed=42):
    base_path = "./models/shapes"
    if ae_arch == "mlp":
        ae = HookedMLP(
            dims=[64 * 64, AE_LATENT_DIM, AE_LATENT_DIM, AE_LATENT_DIM, 64 * 64],
            device=device,
        )
    elif ae_arch == "cnn":
        ae = HookedCNNAutoencoder(latent_dim=AE_LATENT_DIM).to(device)
    elif ae_arch == "vit":
        vit = models.vit_b_16(weights="DEFAULT").to(device)
        ae = HookedModel(vit)

    sae_model_path = f"{base_path}/{name}/model.pt"
    M_path = f"{base_path}/{name}/M.pt"

    if ae_arch != "vit":
        ae_model_name = f"ae_{ae_arch}_seed{seed}_latent256_augTrue.pt"
        autoencoder_model_path = f"./models/{ae_model_name}"
        autoencoder_model = torch.load(autoencoder_model_path, map_location=device)
        ae.load_state_dict(autoencoder_model)

    sae_model = torch.load(sae_model_path, map_location=device)
    if "equivariant" in name:
        M = torch.load(M_path, map_location=device, weights_only=False)
    else:
        M = None

    sae_latent_dim = int(name.split("_")[-1])
    sae_topk = int(name.split("_")[-2])

    if "archetypal" not in name:
        config_path = f"{base_path}/{name}/config.pkl"
        with open(config_path, "rb+") as f:
            config_dict = CPU_Unpickler(f).load()
            config_dict["device"] = device
            config_dict["model"] = ae
            config = SAEConfig(**config_dict)

        sae = SAE(config=config)
        sae.load_state_dict(sae_model)
    else:
        # nb_concepts = int(AE_LATENT_DIM * run["sae_expansion"])
        nb_concepts = sae_latent_dim
        n_clusters = 2_048

        nonlinear_encoder = MLPEncoder(
            input_shape=AE_LATENT_DIM,
            n_components=nb_concepts,
            hidden_dim=128,
            norm_layer=nn.Identity,
            output_activation=nn.Identity,  # don't do relu before topk
            nb_blocks=2,
        ).to(device)

        sae = RATopKSAE(
            input_shape=AE_LATENT_DIM,
            points=torch.empty((n_clusters, AE_LATENT_DIM)),
            nb_concepts=nb_concepts,
            top_k=sae_topk,
            encoder_module=nonlinear_encoder,
        )
        sae.load_state_dict(sae_model)
        config = None

    return {"sae": sae, "ae": ae, "M": M, "config": config}


image_height = 64 if args.ae_architecture != "vit" else 224

N_SHAPES = 8
N_POS = 4
N_ORIENTATIONS = 4

CANONICAL = False

dataset_dir = "./probe_datasets"
if args.ae_architecture == "vit":
    dataset_dir = f"{dataset_dir}_224"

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

probe_list = args.probes

# -- Runs on wandb

print("\n" + "=" * 60)
print("RUNNING PROBE EVALUATIONS")
print("=" * 60)

full_results = []

# Pre-load images once to avoid repeated loading
print("\nLoading images...")
images = torch.load(os.path.join(dataset_dir, "images.pt")).cpu()

indices = torch.randperm(len(images))[: args.n_samples]
images = images[indices]

if args.ae_architecture == "vit":
    with torch.no_grad():
        # Process images in chunks to avoid OOM
        vit = models.vit_b_16(weights="DEFAULT").to(device)
        ae = HookedModel(vit)

        chunk_size = 100  # Adjust based on available memory
        ae_acts_list = []

        with torch.no_grad():
            for i in tqdm(
                range(0, len(images), chunk_size), desc="Processing ViT batches"
            ):
                batch = images[i : i + chunk_size].to(device)
                acts, _ = ae.hooked_forward(batch.unsqueeze(1), hook="ignore")
                ae_acts_list.append(acts.cpu())

        ae_acts = torch.cat(ae_acts_list, dim=0)

print(f"Loaded {len(images)} images")

print("\n" + "-" * 60)
print("Processing configurations...")
print("-" * 60 + "\n")

configs = list(product(args.probe_trunc_lengths, args.probe_sae_topks))

for K, sae_topk in tqdm(configs, desc="Configurations"):

    runs_list = [
        d
        for d in os.listdir("./models/shapes")
        if os.path.isdir(os.path.join("./models/shapes", d))
    ]

    print(runs_list)

    for i, name in tqdm(enumerate(runs_list)):
        vals = name.split("_")
        train_setup = vals[0]
        topk = int(vals[-2])
        ae_arch = vals[-3]

        if topk != sae_topk or ae_arch != args.ae_architecture:
            continue

        run_dict = load_models(name=name, ae_arch=ae_arch)
        ae, sae, M = run_dict["ae"], run_dict["sae"], run_dict["M"]
        ae.device = device
        sae.device = device
        ae = ae.to(device)
        sae = sae.to(device)
        if M is not None:
            M = M.cpu()

        if args.ae_architecture == "vit":
            cached_ae_acts = ae_acts
        else:
            with torch.no_grad():
                cached_ae_acts, _ = ae.hooked_forward(images, hook=hook)

        for dset_name in tqdm(probe_datasets, desc="Probe datasets", leave=False):
            labels = torch.load(
                os.path.join(dataset_dir, f"{dset_name}_labels.pt")
            ).cpu()
            orders = torch.load(os.path.join(dataset_dir, f"{dset_name}_ks.pt")).cpu()

            labels = labels[indices]
            orders = orders[indices]

            inputs = prepare_shapes_probes_datasets(
                sae,
                ae,
                images,
                labels,
                orders,
                hook,
                K,
                M,
                ae_acts=cached_ae_acts,
                subset_size=5_000,  # 20_000,
                chunk_size=100,
            )

            probe_results = probe_dictionary(
                inputs,
                name,
                K,
                probe_list=probe_list,
            )

            probe_results["probe_task"] = dset_name
            probe_results["truncated_recons_mse"] = inputs["truncated_recons_mse"]
            probe_results["untruncated_recons_mse"] = inputs["untruncated_recons_mse"]

            full_results.append(probe_results)

            del inputs, labels, orders

        # Clean up memory after each model
        del ae, sae, M, run_dict, probe_results
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

print("\n" + "-" * 60)
print("Saving results...")
print("-" * 60)

if not full_results:
    print("No results to save. Make sure trained models exist in ./models/shapes/")
    sys.exit(1)

probe_df = pd.concat(full_results)

# Generate unique filename if file exists
filename_str = "./probe_results/results"
base_filename = f"{filename_str}.csv"
filename = base_filename
counter = 1
while os.path.exists(filename):
    filename = f"{filename_str}_{counter}.csv"
    counter += 1

probe_df.to_csv(filename)
print(f"Results saved to: {filename}")
print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
