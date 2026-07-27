import os
from datetime import datetime

from parser import parse_args
import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
import torch.nn as nn
from sae import TopKSAE
from probes import train_galaxy_probes
from torch.utils.data import DataLoader, TensorDataset
from overcomplete.sae import RATopKSAE, MLPEncoder


args = parse_args()


def load_models(name, base_dir, device):
    base_path = os.path.join(base_dir, name)
    transform_matrix_path = f"{base_path}/transform_matrix.pt"
    reflection_matrix_path = f"{base_path}/reflection_matrix.pt"

    transform_matrix = None
    if os.path.exists(transform_matrix_path):
        transform_matrix = torch.load(transform_matrix_path, map_location=device)

    reflection_matrix = None
    if os.path.exists(reflection_matrix_path):
        reflection_matrix = torch.load(reflection_matrix_path, map_location=device)

    # Parse model name: {train_setup}_{loss_type}_{topk}_{latent_dim}
    vals = name.split("_")
    train_setup = vals[0]
    sae_topk = int(vals[-2])
    sae_latent_dim = int(vals[-1])
    input_dim = 384  # MLL23 DINOBloom dimension

    if "archetypal" in train_setup:
        sae_model = torch.load(f"{base_path}/model.pt", map_location=device)

        nonlinear_encoder = MLPEncoder(
            input_shape=input_dim,
            n_components=sae_latent_dim,
            hidden_dim=128,
            norm_layer=nn.Identity,
            output_activation=nn.Identity,
            nb_blocks=2,
        ).to(device)

        sae = RATopKSAE(
            input_shape=input_dim,
            points=torch.empty((256, input_dim)),
            nb_concepts=sae_latent_dim,
            top_k=sae_topk,
            encoder_module=nonlinear_encoder,
        )
        sae.load_state_dict(sae_model)
        sae = sae.to(device)
    else:
        sae = TopKSAE(
            topk=sae_topk,
            input_dim=input_dim,
            latent_dim=sae_latent_dim,
            enc_hidden_dim=128,
            use_pre_encoder_bias=True,
            constrain_unit_decoder=True,
            device=device,
        )
        state_dict = torch.load(f"{base_path}/model.pt", map_location=device)
        sae.load_state_dict(state_dict)

    return sae, transform_matrix, reflection_matrix, train_setup, sae_topk


device = torch.device("cpu")
print(f"Using device: {device}")

MODELS_DIR = args.save_path or "./models/cyto"

if not os.path.isdir(MODELS_DIR):
    print(f"No models directory found at {MODELS_DIR}. Train models first.")
    exit(1)

runs_list = [
    d for d in os.listdir(MODELS_DIR)
    if os.path.isdir(os.path.join(MODELS_DIR, d))
]

print(f"{len(runs_list)} model(s) found in {MODELS_DIR}")

BATCH_SIZE = 16

results = []
for name in tqdm(runs_list):
    sae, M, Q, train_setup, sae_topk = load_models(name, MODELS_DIR, device=device)

    # Determine sym_group from data availability
    # Default to C4, use D4 if reflection matrix exists
    sym_group = "D4" if Q is not None else "C4"
    n_group = 8 if sym_group == "D4" else 4

    num_params = sum(p.numel() for p in sae.parameters())
    if M is not None:
        num_params += M.size(0) ** 2

    data_path = "./data/mll23_activations"
    hook = 11
    train_data = torch.load(
        os.path.join(data_path, f"train_layer{hook}_{sym_group}.pt")
    )
    test_data = torch.load(
        os.path.join(data_path, f"test_layer{hook}_{sym_group}.pt")
    )

    N_BATCHES = 512
    n_samples = min(N_BATCHES * BATCH_SIZE, len(train_data["activations"]))

    sae_trainloader = DataLoader(
        TensorDataset(
            train_data["activations"][:n_samples],
            train_data["labels"][:n_samples],
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    sae_testloader = DataLoader(
        TensorDataset(
            test_data["activations"][:n_samples],
            test_data["labels"][:n_samples],
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    def collect_data(dl):
        """Collect activations, latents, targets, and orders from a dataloader."""
        acts, sae_latents_list, targets, orders_list = [], [], [], []

        with torch.no_grad():
            for x, y in tqdm(dl, leave=False):
                x = x.to(device)
                y = y.to(device)

                for k in range(n_group):
                    batch_size = x.size(0)
                    all_idx = torch.arange(x.size(0)).int()
                    rot_idx = torch.ones(batch_size).int() * k

                    acts_rot = x[all_idx, rot_idx]
                    acts_rot = acts_rot.reshape(-1, x.size(-1))

                    if "archetypal" in train_setup:
                        _, latents = sae.encode(acts_rot)
                    else:
                        latents = torch.tensor(
                            sae.encode(acts_rot.reshape(-1, acts_rot.size(-1)))
                        ).to(device)

                    if latents.dim() > 2:
                        latents = latents.reshape(
                            acts_rot.size(0), acts_rot.size(1), -1
                        )

                    latents = latents.reshape(x.size(0), -1, latents.size(-1))
                    latents = latents.mean(dim=1)

                    acts_rot = acts_rot.reshape(x.size(0), -1, acts_rot.size(-1))
                    acts_rot = acts_rot.mean(dim=1)

                    acts.append(acts_rot.cpu().numpy())
                    sae_latents_list.append(latents.cpu().numpy())
                    targets.append(y.cpu().numpy())
                    orders_list.append(np.full(y.size(0), k))

        return (
            np.vstack(acts),
            np.concatenate(sae_latents_list),
            np.concatenate(targets),
            np.concatenate(orders_list),
        )

    train_acts, train_latents, train_targets, train_orders = collect_data(
        sae_trainloader
    )
    test_acts, test_latents, test_targets, test_orders = collect_data(sae_testloader)

    for probe_topk in args.probe_trunc_lengths:
        for probe_method in ["logistic"]:
            act_probe_evals = train_galaxy_probes(
                train_acts,
                train_targets,
                test_acts,
                test_targets,
                probe_method=probe_method,
            )
            latent_probe_evals = train_galaxy_probes(
                train_latents,
                train_targets,
                test_latents,
                test_targets,
                probe_method=probe_method,
                topk=probe_topk,
            )

            result_row = {
                "model": name,
                "train_setup": train_setup,
                "sae_topk": sae_topk,
                "sym_group": sym_group,
                "probe_method": probe_method,
                "probe_topk": probe_topk,
                "num_params": num_params,
            }

            for k, v in act_probe_evals.items():
                result_row[f"act_{k}"] = v
            for k, v in latent_probe_evals.items():
                result_row[f"latent_{k}"] = v

            results.append(result_row)

if not results:
    print("No results to save.")
else:
    results_df = pd.DataFrame(results)
    os.makedirs("probe_results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df.to_csv(f"probe_results/CYTO_PROBES_{timestamp}.csv", index=False)
    print(f"Saved results to probe_results/CYTO_PROBES_{timestamp}.csv")
