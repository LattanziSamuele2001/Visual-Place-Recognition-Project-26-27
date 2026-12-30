"""Command-line arguments for training and evaluating VPR models."""

import argparse
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train or evaluate visual place recognition models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("evaluate", "train", "validate"), required=True)
    parser.add_argument("--backbone", choices=("resnet18", "resnet50"), default="resnet18")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    parser.add_argument(
        "--checkpoint", type=Path, nargs="*", default=[],
        help="trained checkpoint(s) to evaluate/validate",
    )
    parser.add_argument("--skip-baseline", action="store_true",
                        help="do not evaluate the ImageNet + GAP baseline")
    parser.add_argument("--baseline-crop-layers", nargs="+", default=["layer4"],
                        choices=("layer3", "layer4"),
                        help="feature maps on which the ImageNet GAP baseline is computed")
    parser.add_argument("--resume", type=Path, help="checkpoint to resume training from")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/resnet18_gem"))
    parser.add_argument("--positive-dist-threshold", type=float, default=25.0)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    # model
    parser.add_argument("--aggregation", choices=("avg", "gem", "netvlad", "salad"), default="gem")
    parser.add_argument("--crop-layer", choices=("layer3", "layer4"), default="layer3",
                        help="last ResNet stage kept (layer3 = conv4, layer4 = conv5)")
    parser.add_argument(
        "--backbone-training", choices=("frozen", "last_stage", "full"), default="full",
        help="freeze the backbone, train only its last kept stage, or fine-tune it all",
    )
    parser.add_argument("--netvlad-clusters", type=int, default=64)
    parser.add_argument("--netvlad-init-images", type=int, default=500,
                        help="training images used for the k-means init of NetVLAD")
    parser.add_argument("--salad-clusters", type=int, default=64)
    parser.add_argument("--salad-cluster-dim", type=int, default=128)
    parser.add_argument("--salad-token-dim", type=int, default=256)
    # optimisation
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=1000,
                        help="upper bound on iterations per epoch")
    parser.add_argument("--batch-size", type=int, default=32, help="places per training batch")
    parser.add_argument("--images-per-place", type=int, default=4)
    parser.add_argument("--min-images-per-place", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--optimizer", choices=("sgd", "adam", "adamw"), default="adamw")
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-lr-mult", type=float, default=1.0,
                        help="learning-rate multiplier for the aggregation layer")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=0,
                        help="early stopping on validation R@1 (0 = disabled)")
    parser.add_argument(
        "--similarity-margin", type=float, default=0.5,
        help="negative-pair cosine-similarity margin of the contrastive loss",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)
