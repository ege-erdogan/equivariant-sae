import sys
import os

sys.path.insert(0, "..")
import random
from parser import parse_args
import torch
from utils import load_gz2, load_galaxy_mnist
from nnsight import NNsight
import timm
from sae import ZooBotActivationCatcher, TopKSAE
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
train_data = torch.load(
    os.path.join(data_path, f"20_rotation_dataset_hook{args.hook}_train.pt")
)
test_data = torch.load(
    os.path.join(data_path, f"20_rotation_dataset_hook{args.hook}_test.pt")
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
    activation_catcher=None,
    device=device,
)

if args.train_setup == "equivariant":
    M = sae.train_M(
        sae_trainloader,
        epochs=args.M_epochs,
        lr=args.M_learning_rate,
        hook=int(args.hook),
        orbit_size=args.orbit_size,
    )

    M_evals = sae.eval_M(
        M=M,
        trainloader=sae_trainloader,
        testloader=sae_testloader,
        orbit_size=args.orbit_size,
        hook=int(args.hook),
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
