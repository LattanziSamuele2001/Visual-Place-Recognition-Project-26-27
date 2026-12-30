"""Main command-line entry point for the VPR project experiments."""

import json

import torch

from evaluation import evaluate_benchmarks, validation_recall
from models import ResNetDescriptor
from parser import parse_args
from training import make_split, train
from utils import seed_everything


def _validate_args(args):
    if args.num_workers < 0 or args.eval_batch_size < 1:
        raise ValueError("Worker count must be non-negative and evaluation batch size positive.")
    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 1:
        raise ValueError("Epochs, steps per epoch, and batch size must be positive.")
    if args.images_per_place < 2 or args.min_images_per_place < 1:
        raise ValueError("--images-per-place must be at least two and minimum images positive.")
    if not -1.0 <= args.similarity_margin <= 1.0:
        raise ValueError("--similarity-margin must be between -1 and 1.")
    if args.positive_dist_threshold < 0:
        raise ValueError("--positive-dist-threshold must be non-negative.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay non-negative.")
    if args.mode in ("train", "validate") and not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between zero and one.")
    if args.mode == "train" and args.checkpoint:
        raise ValueError("--checkpoint is for evaluation; use --resume when training.")
    if args.mode != "train" and args.resume is not None:
        raise ValueError("--resume is only valid with --mode train.")


def _write_results(path, results):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(results, indent=2) + "\n")
    temporary_path.replace(path)


def _models_to_evaluate(args, device):
    """ImageNet GAP baseline(s) (no fine-tuning) followed by the given checkpoints."""
    models = []
    if not args.skip_baseline:
        for crop_layer in args.baseline_crop_layers:
            model = ResNetDescriptor(
                "avg", pretrained=True, backbone_training="frozen",
                backbone_name=args.backbone, crop_layer=crop_layer,
            ).to(device)
            models.append((f"ImageNet {args.backbone} ({crop_layer}) + GAP", model))
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if "model_config" not in checkpoint or "model_state_dict" not in checkpoint:
            raise ValueError(f"{path} is missing model metadata (old checkpoint format?).")
        model = ResNetDescriptor.from_config(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        config = checkpoint["model_config"]
        name = (f"GSV-XS {config['backbone_name']} ({config['crop_layer']}, "
                f"{config['backbone_training']}) + {config['aggregation']} [{path.parent.name}, "
                f"epoch {checkpoint['epoch']}]")
        models.append((name, model))
    return models


def main(argv=None):
    args = parse_args(argv)
    _validate_args(args)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; input resolution: 224x224")

    if args.mode == "train":
        train(args, device)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    if args.mode == "validate":
        places, _, validation_ids, _, split_stats = make_split(args)
        for model_name, model in _models_to_evaluate(args, device):
            recalls = validation_recall(model, places, validation_ids, device, args)
            all_results[model_name] = {
                "embedding_dim": model.output_dim, "model_config": model.model_config,
                **{f"validation_R@{n}": r for n, r in zip((1, 5, 10, 20), recalls)},
            }
            print(f"{model_name}: validation R@1/5/10/20 = {recalls}")
        result_path = args.output_dir / "validation_results.json"
    else:
        for model_name, model in _models_to_evaluate(args, device):
            print(f"\nEvaluating {model_name} (dim={model.output_dim})")
            all_results[model_name] = {
                "embedding_dim": model.output_dim,
                "model_config": model.model_config,
                "benchmarks": evaluate_benchmarks(model, args.data_root, device, args),
            }
        result_path = args.output_dir / "results.json"
    _write_results(result_path, all_results)
    print(f"Saved metrics to {result_path}")


if __name__ == "__main__":
    main()
