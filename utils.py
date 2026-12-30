"""Training helpers, reproducibility, loss and checkpoint persistence."""

import random

import numpy as np
import torch


def seed_everything(seed):
    """Set seed for reproducibility across common Python ML libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN (at the cost of some speed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def contrastive_loss(descriptors, labels, margin=0.5):
    """Contrastive loss (Hadsell et al., CVPR 2006) on cosine similarity.

    Same formulation as pytorch-metric-learning ``ContrastiveLoss`` with
    ``CosineSimilarity`` (pos_margin=1, neg_margin=m) and the default
    ``AvgNonZeroReducer``, i.e. the contrastive baseline of GSV-Cities [1].
    Descriptors are L2-normalised, s_ij = <f_i, f_j>. Over all pairs i != j in
    the batch (positive pair <=> same place ID):

        L = 1/|P+| * sum_{(i,j) in P} [1 - s_ij]_+  +  1/|N+| * sum_{(i,j) in N} [s_ij - m]_+

    where P+/N+ are the pairs with non-zero loss. Since ||f_i - f_j||^2 = 2 - 2 s_ij,
    this equals Hadsell's loss with squared distances: positives are pulled
    together, negatives are pushed until their squared distance exceeds 2 - 2m.
    """
    descriptors = descriptors.float()
    similarities = descriptors @ descriptors.T
    same_place = labels.unsqueeze(0) == labels.unsqueeze(1)
    not_self = ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive_mask = same_place & not_self
    negative_mask = ~same_place

    positive_losses = (1.0 - similarities[positive_mask]).clamp(min=0)
    negative_losses = (similarities[negative_mask] - margin).clamp(min=0)

    def _avg_non_zero(losses):
        non_zero = losses > 0
        if non_zero.any():
            return losses[non_zero].mean()
        return losses.sum() * 0.0  # keeps the graph, gradient is zero

    return _avg_non_zero(positive_losses) + _avg_non_zero(negative_losses)


def training_config(args):
    """Settings that must be identical when resuming a run."""
    config = {
        "batch_size": args.batch_size,
        "images_per_place": args.images_per_place,
        "min_images_per_place": args.min_images_per_place,
        "val_fraction": args.val_fraction,
        "steps_per_epoch": args.steps_per_epoch,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "head_lr_mult": args.head_lr_mult,
        "seed": args.seed,
    }
    if args.scheduler == "cosine":
        config["epochs"] = args.epochs  # the cosine schedule depends on the total
    return config


def save_checkpoint(path, model, optimizer, scaler, scheduler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "model_config": model.model_config,
        "output_dim": model.output_dim,
        "similarity_margin": args.similarity_margin,
        "training_split_hash": getattr(args, "training_split_hash", None),
        "training_config": training_config(args),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
