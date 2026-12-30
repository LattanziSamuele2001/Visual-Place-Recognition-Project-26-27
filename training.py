"""GSV-XS training loop and resumable checkpoint handling."""

import hashlib
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.test_dataset import PathDataset
from datasets.train_dataset import PlaceDataset, group_gsv_images
from datasets.transforms import make_transform
from evaluation import validation_recall
from models import ResNetDescriptor
from utils import contrastive_loss, save_checkpoint, training_config


def _restore_rng_state(checkpoint):
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])


def _write_json(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(data, indent=2) + "\n")
    temporary_path.replace(path)


def make_split(args):
    """Place-disjoint train/validation split of GSV-XS, deterministic given the seed."""
    places = group_gsv_images(args.train_dir, args.min_images_per_place)
    all_ids = sorted(places)
    if len(all_ids) < 2:
        raise ValueError("GSV-XS must contain at least two eligible places.")
    rng = np.random.default_rng(args.seed)
    shuffled_ids = rng.permutation(all_ids)
    val_count = max(1, round(len(all_ids) * args.val_fraction))
    if val_count >= len(all_ids):
        raise ValueError("The validation split leaves no training places.")
    validation_ids = sorted(shuffled_ids[:val_count].tolist())
    training_ids = sorted(shuffled_ids[val_count:].tolist())
    split_payload = json.dumps(
        {"train": training_ids, "validation": validation_ids}, separators=(",", ":")
    )
    split_hash = hashlib.sha256(split_payload.encode()).hexdigest()
    n_train_img = sum(len(places[p]) for p in training_ids)
    n_val_img = sum(len(places[p]) for p in validation_ids)
    stats = {
        "split_seed": args.seed,
        "val_fraction_of_places": args.val_fraction,
        "min_images_per_place": args.min_images_per_place,
        "train_places": len(training_ids),
        "validation_places": len(validation_ids),
        "train_images": n_train_img,
        "validation_images": n_val_img,
        "train_images_pct": round(100 * n_train_img / (n_train_img + n_val_img), 2),
        "validation_images_pct": round(100 * n_val_img / (n_train_img + n_val_img), 2),
        "split_hash": split_hash,
    }
    return places, training_ids, validation_ids, split_hash, stats


@torch.no_grad()
def initialize_netvlad(model, places, training_ids, device, args):
    """k-means initialisation of NetVLAD centroids on local features of training images."""
    from sklearn.cluster import KMeans

    rng = random.Random(args.seed)
    all_paths = [path for place_id in training_ids for path in places[place_id]]
    paths = rng.sample(all_paths, min(args.netvlad_init_images, len(all_paths)))
    loader = DataLoader(
        PathDataset(paths, make_transform()), batch_size=args.eval_batch_size,
        num_workers=args.num_workers, shuffle=False,
    )
    descriptors_per_image = 100
    sampled = []
    model.eval()
    generator = torch.Generator().manual_seed(args.seed)
    for images, _ in loader:
        features = model.extract_features(images.to(device)).float()
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        features = features.flatten(2).permute(0, 2, 1).cpu()  # [B, HW, C]
        for image_features in features:
            count = min(descriptors_per_image, image_features.shape[0])
            index = torch.randperm(image_features.shape[0], generator=generator)[:count]
            sampled.append(image_features[index])
    descriptors = torch.cat(sampled).numpy().astype(np.float32)
    print(f"NetVLAD init: k-means with {args.netvlad_clusters} clusters on "
          f"{len(descriptors)} local features from {len(paths)} images")
    kmeans = KMeans(n_clusters=args.netvlad_clusters, n_init=1, max_iter=100,
                    random_state=args.seed).fit(descriptors)
    model.aggregator.init_params(kmeans.cluster_centers_.astype(np.float32), descriptors)


def build_model(args, pretrained):
    return ResNetDescriptor(
        args.aggregation,
        pretrained=pretrained,
        backbone_training=args.backbone_training,
        backbone_name=args.backbone,
        crop_layer=args.crop_layer,
        netvlad_clusters=args.netvlad_clusters,
        salad_clusters=args.salad_clusters,
        salad_cluster_dim=args.salad_cluster_dim,
        salad_token_dim=args.salad_token_dim,
    )


def build_optimizer(model, args):
    head_ids = {id(p) for p in model.head_parameters()}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    head_params = [p for p in model.head_parameters() if p.requires_grad]
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.learning_rate})
    if head_params:
        groups.append({"params": head_params, "lr": args.learning_rate * args.head_lr_mult})
    if not groups:
        raise ValueError("No trainable parameters: e.g. GAP with a frozen backbone is "
                         "just the ImageNet baseline, evaluate it instead of training it.")
    if args.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=args.learning_rate, momentum=0.9,
                               weight_decay=args.weight_decay)
    if args.optimizer == "adam":
        return torch.optim.Adam(groups, lr=args.learning_rate, weight_decay=args.weight_decay)
    return torch.optim.AdamW(groups, lr=args.learning_rate, weight_decay=args.weight_decay)


def train(args, device):
    places, training_ids, validation_ids, split_hash, split_stats = make_split(args)
    args.training_split_hash = split_hash

    too_small_train = [p for p in training_ids if len(places[p]) < args.images_per_place]
    too_small_validation = [p for p in validation_ids if len(places[p]) < 2]
    if too_small_train or too_small_validation:
        raise ValueError(
            "Not enough images per place for the requested training/validation sampling; "
            "lower the minimum-image threshold or adjust --images-per-place."
        )
    if len(training_ids) < args.batch_size:
        raise ValueError(
            f"Only {len(training_ids)} training places are available, fewer than "
            f"--batch-size={args.batch_size}."
        )
    print(f"GSV-XS split: {split_stats}")

    training_dataset = PlaceDataset(
        {place_id: places[place_id] for place_id in training_ids},
        make_transform(training=True),
        args.images_per_place,
    )
    training_loader = DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=True,
    )
    steps_per_epoch = min(len(training_loader), args.steps_per_epoch)

    model = build_model(args, pretrained=args.resume is None).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Model: {model.model_config}; descriptor dim={model.output_dim}; "
          f"trainable params={n_trainable:,}/{n_total:,}")
    if args.aggregation == "netvlad" and args.resume is None:
        initialize_netvlad(model, places, training_ids, device, args)

    optimizer = build_optimizer(model, args)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs * steps_per_epoch
        )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_recall = 1, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("model_config") != model.model_config:
            raise ValueError(
                f"Resume checkpoint model {checkpoint.get('model_config')} does not match "
                f"{model.model_config}."
            )
        if checkpoint.get("similarity_margin") != args.similarity_margin:
            raise ValueError("Resume checkpoint similarity margin does not match --similarity-margin.")
        saved_config = checkpoint.get("training_config") or {}
        current_config = training_config(args)
        mismatched = [k for k, v in saved_config.items() if current_config.get(k) != v]
        if mismatched:
            raise ValueError("Resume checkpoint training settings do not match: " + ", ".join(mismatched))
        saved_split_hash = checkpoint.get("training_split_hash")
        if saved_split_hash and saved_split_hash != args.training_split_hash:
            raise ValueError("Resume checkpoint was created with a different GSV-XS place split.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_recall = checkpoint["best_validation_recall_at_1"]
        _restore_rng_state(checkpoint)
        print(f"Resuming at epoch {start_epoch} from {args.resume}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "split.json", {
        **split_stats, "train_place_ids": training_ids, "validation_place_ids": validation_ids,
    })
    history_path = args.output_dir / "training_history.json"
    previous_history = (
        json.loads(history_path.read_text()) if args.resume and history_path.is_file() else {}
    )
    history = [h for h in previous_history.get("history", []) if h["epoch"] < start_epoch]
    best_epoch = previous_history.get("best_epoch", start_epoch - 1)
    stopped_early = False

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_total, steps, start_time = 0.0, 0, time.time()
        for images, labels in training_loader:
            images = images.flatten(0, 1).to(device, non_blocking=True)
            labels = labels.flatten().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                descriptors = model(images)
            loss = contrastive_loss(descriptors, labels, args.similarity_margin)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            loss_total += loss.item()
            steps += 1
            if steps >= steps_per_epoch:
                break
        if steps == 0:
            raise RuntimeError("The training data loader produced no batches.")
        train_time = time.time() - start_time
        val_recalls = validation_recall(model, places, validation_ids, device, args)
        current_recall = val_recalls[0]
        improved = current_recall > best_recall
        if improved:
            best_recall, best_epoch = current_recall, epoch
        mean_loss = loss_total / steps
        history.append({
            "epoch": epoch,
            "mean_train_loss": mean_loss,
            "train_steps": steps,
            "train_time_s": round(train_time, 1),
            "lr": optimizer.param_groups[0]["lr"],
            "validation_R@1": val_recalls[0],
            "validation_R@5": val_recalls[1],
            "validation_R@10": val_recalls[2],
            "validation_R@20": val_recalls[3],
        })
        print(f"Epoch {epoch}/{args.epochs}: loss={mean_loss:.4f}, "
              f"validation R@1/R@5/R@10/R@20={val_recalls} ({train_time:.0f}s train)",
              flush=True)
        save_checkpoint(args.output_dir / "last.pt", model, optimizer, scaler, scheduler,
                        epoch, best_recall, args)
        if improved:
            save_checkpoint(args.output_dir / "best.pt", model, optimizer, scaler, scheduler,
                            epoch, best_recall, args)
        if args.patience > 0 and epoch - best_epoch >= args.patience:
            stopped_early = True
        _write_json(history_path, {
            "model_config": model.model_config,
            "output_dim": model.output_dim,
            "backbone_training": args.backbone_training,
            "backbone": args.backbone,
            "similarity_margin": args.similarity_margin,
            "training_args": {
                "epochs": args.epochs,
                **training_config(args),
                "patience": args.patience,
            },
            "split": split_stats,
            "history": history,
            "best_epoch": best_epoch,
            "best_validation_R@1": best_recall,
            "stopped_early": stopped_early,
        })
        if stopped_early:
            print(f"Early stopping: no validation R@1 improvement for {args.patience} epochs "
                  f"(best epoch {best_epoch}).")
            break
