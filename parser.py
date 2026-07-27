import sys
from argparse import ArgumentParser


def parse_args(args=sys.argv[1:]):
    parser = ArgumentParser()

    # symmetry group
    parser.add_argument("--sym-group", type=str, default="C4", choices=["C4", "D4"])

    # toy sae experiment settings
    parser.add_argument("--sae-type", type=str)
    parser.add_argument("--sae-latent-dim", type=int)
    parser.add_argument("--orbit-size", type=int, default=8)
    parser.add_argument("--lambda-mse", type=float, default=1.0)
    parser.add_argument("--lambda-l1", type=float, default=0.0)
    parser.add_argument("--lambda-sym", type=float, default=1.0)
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
    parser.add_argument("--ae-augment", action="store_true")
    parser.add_argument(
        "--ae-architecture",
        type=str,
        default="mlp",
        choices=["mlp", "cnn", "vit", "gat", "zoobot"],
    )
    parser.add_argument("--input-dim", type=int)

    # SAE config
    # parser.add_argument("--sae-update-dec-on-invariance", action="store_true")
    parser.add_argument("--sae-loss-type", type=str, default="original")
    parser.add_argument("--sae-activation", type=str, default="topk")
    parser.add_argument("--sae-topk", type=int, default=3)
    parser.add_argument("--sae-tied-weights", action="store_true")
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
    parser.add_argument("--sae-stop-at-dead-latents", action="store_true")
    parser.add_argument("--sae-hidden-dim", type=int, default=8)
    parser.add_argument("--hook", type=str)

    # train setup
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=16)

    # learning the transform matrix
    parser.add_argument("--M-epochs", type=int, default=50)
    parser.add_argument("--M-train-on-all-k", action="store_true")
    parser.add_argument(
        "--M-optim-method", type=str, choices=["lbfgs", "adam"], default="adam"
    )
    parser.add_argument("--M-learning-rate", type=float, default=1e-3)

    # experiment setup
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=10_000)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--n-arch-clusters", type=int)

    # probes
    parser.add_argument("--probe-trunc-lengths", type=int, nargs="*")
    parser.add_argument("--probe-sae-topks", type=int, nargs="*")
    parser.add_argument("--probes", type=str, nargs="*", default=["xgboost"])

    args = parser.parse_args(args)
    return args
