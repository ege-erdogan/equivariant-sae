import sys
import os

sys.path.insert(0, "..")
import random
from parser import parse_args
import torch
from sae import TopKSAE
from torch.utils.data import TensorDataset, DataLoader


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

args = parse_args()

AUGMENT_SAE = "normal" in args.train_setup
EPOCHS = int(args.epochs / args.orbit_size) if AUGMENT_SAE else args.epochs

if args.seed > 0:
    torch.manual_seed(args.seed)
    random.seed(args.seed)

model_name = f"{args.train_setup}_{args.sae_loss_type}_{args.sae_topk}_{args.input_dim * args.sae_expansion}"

data_path = "./data"
sym_suffix = f"_{args.sym_group}" if args.sym_group != "C4" else ""
train_data = torch.load(
    os.path.join(data_path, f"20_rotation_dataset_hook{args.hook}_train{sym_suffix}.pt")
)
test_data = torch.load(
    os.path.join(data_path, f"20_rotation_dataset_hook{args.hook}_test{sym_suffix}.pt")
)

sae_trainloader = DataLoader(
    TensorDataset(train_data["activations"], train_data["labels"]),
    batch_size=args.batch_size,
    shuffle=True,
)

sae_testloader = DataLoader(
    TensorDataset(test_data["activations"], test_data["labels"]),
    batch_size=args.batch_size,
    shuffle=False,
)

sae_latent_dim = args.input_dim * args.sae_expansion

if "wide" in args.train_setup:
    sae_latent_dim *= args.orbit_size

sae = TopKSAE(
    topk=args.sae_topk,
    input_dim=args.input_dim,
    latent_dim=sae_latent_dim,
    enc_hidden_dim=args.sae_hidden_dim,
    use_pre_encoder_bias=args.pre_encoder_bias,
    constrain_unit_decoder=args.sae_unit_decoder,
    device=device,
)

if args.train_setup == "equivariant":
    sym_group = getattr(args, "sym_group", "C4")
    M_result = sae.train_M(
        sae_trainloader,
        epochs=args.M_epochs,
        lr=args.M_learning_rate,
        hook=int(args.hook),
        orbit_size=args.orbit_size,
        sym_group=sym_group,
    )

    if sym_group == "D4":
        M, Q = M_result
    else:
        M = M_result
        Q = None

    M_evals = sae.eval_M(
        M=M,
        trainloader=sae_trainloader,
        testloader=sae_testloader,
        orbit_size=args.orbit_size,
        hook=int(args.hook),
        Q=Q,
        sym_group=sym_group,
    )

    print(f"M evals: {M_evals}")

history = sae.train_sae(
    sae_trainloader,
    loss_type=args.sae_loss_type,
    base_model=None,
    hook=int(args.hook),
    epochs=EPOCHS,
    lr=args.learning_rate,
)

sae_evals = sae.eval_sae(
    sae_trainloader, sae_testloader, hook=int(args.hook), orbit_size=args.orbit_size
)

print(f"SAE evals: {sae_evals}")

if args.save_path is not None:
    save_path = args.save_path
    os.makedirs(f"{save_path}/{model_name}", exist_ok=True)
    sae.save(f"{save_path}/{model_name}/model.pt")
    if args.train_setup == "equivariant":
        torch.save(M, f"{save_path}/{model_name}/M.pt")
        if Q is not None:
            torch.save(Q, f"{save_path}/{model_name}/Q.pt")
