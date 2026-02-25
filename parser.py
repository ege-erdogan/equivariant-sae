import sys
from argparse import ArgumentParser
import random
import string


def parse_args(args=sys.argv[1:]):
    parser = ArgumentParser()

    # toy sae experiment settings
    parser.add_argument("--n-features", type=int, default=8)
    parser.add_argument("--sae-type", type=str)
    parser.add_argument("--sae-latent-dim", type=int)
    parser.add_argument("--dim-feature", type=int, default=16)
    parser.add_argument("--orbit-size", type=int, default=8)
    parser.add_argument("--lambda-mse", type=float, default=1.0)
    parser.add_argument("--lambda-l1", type=float, default=0.0)
    parser.add_argument("--lambda-sym", type=float, default=1.0)
    parser.add_argument(
        "--sym-loss-type", type=str, default="NA", choices=["output", "latent", "NA"]
    )
    parser.add_argument(
        "--train-setup",
        type=str,
        default="normal",
        choices=[
            "normal",
            "augmented",
            "invariant",
            "normal-wide",
            "equivariant",
            "archetypal",
            "archetypal-wide",
        ],
    )
    parser.add_argument("--ae-latent-dim", type=int, default=4)
    parser.add_argument("--ae-epochs", type=int, default=25)
    parser.add_argument("--ae-dims", type=int, nargs="*", default=[32, 32, 32])
    parser.add_argument("--ae-augment", action="store_true")
    parser.add_argument(
        "--ae-architecture",
        type=str,
        default="mlp",
        choices=["mlp", "cnn", "vit", "gat", "zoobot"],
    )
    parser.add_argument("--input-dim", type=int)
    parser.add_argument("--ae-num-heads", type=int, default=4)
    parser.add_argument("--ae-num-layers", type=int, default=3)
    parser.add_argument("--ae-learning-rate", type=float, default=1e-3)

    # SAE config
    # parser.add_argument("--sae-update-dec-on-invariance", action="store_true")
    parser.add_argument("--sae-loss-type", type=str, default="original")
    parser.add_argument("--sae-activation", type=str, default="topk")
    parser.add_argument("--sae-topk", type=int, default=3)
    parser.add_argument("--sae-tied-weights", action="store_true")
    parser.add_argument("--sae-normalize-inputs", action="store_true")
    parser.add_argument("--sae-unit-decoder", action="store_true")
    parser.add_argument(
        "--sae-enc-type",
        type=str,
        default="linear",
        choices=["linear", "nonlinear", "residual"],
    )
    parser.add_argument(
        "--sae-enc-activation", type=str, default="silu", choices=["relu", "silu"]
    )
    parser.add_argument("--pre-encoder-bias", action="store_true")
    parser.add_argument("--sae-expansion", type=int)
    parser.add_argument("--sae-dec-nonlinear", action="store_true")
    parser.add_argument("--sae-stop-at-dead-latents", action="store_true")
    parser.add_argument("--sae-hidden-dim", type=int, default=8)
    parser.add_argument("--twostep-subtract-prediction", action="store_true")
    parser.add_argument("--hook", type=str)

    # train setup
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--n-train-batches", type=int, default=128)
    parser.add_argument("--n-eval-batches", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=16)

    # learning the transform matrix
    parser.add_argument("--M-epochs", type=int, default=50)
    parser.add_argument("--M-train-on-all-k", action="store_true")
    parser.add_argument("--M-project-after-optim", action="store_true")
    parser.add_argument(
        "--M-optim-method", type=str, choices=["lbfgs", "adam"], default="adam"
    )
    parser.add_argument("--M-learning-rate", type=float, default=1e-3)

    # experiment setup
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--n-samples", type=int, default=10_000)
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rotation-axis", type=str, default="x")

    parser.add_argument("--n-arch-clusters", type=int)

    parser.add_argument("--sae-reanim-loss", action="store_true")

    # probes
    parser.add_argument("--probe-trunc-lengths", type=int, nargs="*")
    parser.add_argument("--probe-hooks", type=str, nargs="*")
    parser.add_argument("--probe-sae-topks", type=int, nargs="*")
    parser.add_argument("--probes", type=str, nargs="*", default=["xgboost"])

    args = parser.parse_args(args)

    if args.wandb_name is not None:
        unique_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
        args.wandb_name = f"{args.wandb_name}_{unique_id}"

    return args
