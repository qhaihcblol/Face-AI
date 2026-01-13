import os
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..datasets.dataset import FaceDataset, make_balanced_sampler, compute_class_weights
from ..datasets.transform import get_train_transform, get_val_transform
from ..models.iresnet_agrmodel import AGRModel
from ..utils.utils import (
    get_device,
    set_seed,
    count_parameters,
    format_time,
    save_training_history,
    load_model,
    save_checkpoint,
    build_backbone,
)
from ..config.iresnet_config import get_config


TASK_WEIGHTS = {"age": 3.0, "gender": 1.0, "race": 2.0}


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion_age: nn.Module,
    criterion_gender: nn.Module,
    criterion_race: nn.Module,
    device: torch.device,
    epoch: int,
    num_epochs: int,
    scaler: torch.cuda.amp.GradScaler,
    max_grad_norm: float,
) -> Dict:
    """Train one epoch for multi-task learning with task-specific weights"""
    model.train()
    running_loss = 0.0
    correct_age = correct_gender = correct_race = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

    for images, labels in pbar:
        images = images.to(device)
        age_labels = labels["age"].to(device)
        gender_labels = labels["gender"].to(device)
        race_labels = labels["race"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            outputs = model(images)
            loss_age = criterion_age(outputs["age"], age_labels)
            loss_gender = criterion_gender(outputs["gender"], gender_labels)
            loss_race = criterion_race(outputs["race"], race_labels)

            loss = (
                TASK_WEIGHTS["age"] * loss_age
                + TASK_WEIGHTS["gender"] * loss_gender
                + TASK_WEIGHTS["race"] * loss_race
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        # metrics
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total += batch_size

        pred_age = outputs["age"].argmax(1)
        pred_gender = outputs["gender"].argmax(1)
        pred_race = outputs["race"].argmax(1)

        correct_age += (pred_age == age_labels).sum().item()
        correct_gender += (pred_gender == gender_labels).sum().item()
        correct_race += (pred_race == race_labels).sum().item()

        pbar.set_postfix(
            {
                "loss": f"{running_loss / total:.4f}",
                "age_acc": f"{100 * correct_age / total:.2f}%",
                "gender_acc": f"{100 * correct_gender / total:.2f}%",
                "race_acc": f"{100 * correct_race / total:.2f}%",
            }
        )
    age_acc = 100 * correct_age / total
    gender_acc = 100 * correct_gender / total
    race_acc = 100 * correct_race / total
    avg_acc = 0.6 * age_acc + 0.3 * race_acc + 0.1 * gender_acc

    return {
        "loss": running_loss / total,
        "age_acc": age_acc,
        "gender_acc": gender_acc,
        "race_acc": race_acc,
        "avg_acc": avg_acc,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion_age: nn.Module,
    criterion_gender: nn.Module,
    criterion_race: nn.Module,
    device: torch.device,
) -> Dict:
    """Validate multi-task model with task-specific weights"""
    model.eval()
    running_loss = 0.0
    correct_age = 0
    correct_gender = 0
    correct_race = 0
    total = 0

    for images, labels in tqdm(val_loader, desc="Validating"):
        images = images.to(device)
        age_labels = labels["age"].to(device)
        gender_labels = labels["gender"].to(device)
        race_labels = labels["race"].to(device)

        outputs = model(images)
        loss_age = criterion_age(outputs["age"], age_labels)
        loss_gender = criterion_gender(outputs["gender"], gender_labels)
        loss_race = criterion_race(outputs["race"], race_labels)
        loss = (
            TASK_WEIGHTS["age"] * loss_age
            + TASK_WEIGHTS["gender"] * loss_gender
            + TASK_WEIGHTS["race"] * loss_race
        )

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total += batch_size

        pred_age = outputs["age"].argmax(1)
        pred_gender = outputs["gender"].argmax(1)
        pred_race = outputs["race"].argmax(1)

        correct_age += (pred_age == age_labels).sum().item()
        correct_gender += (pred_gender == gender_labels).sum().item()
        correct_race += (pred_race == race_labels).sum().item()

    val_loss = running_loss / total
    val_age_acc = 100.0 * correct_age / total
    val_gender_acc = 100.0 * correct_gender / total
    val_race_acc = 100.0 * correct_race / total
    val_avg_acc = 0.6 * val_age_acc + 0.3 * val_race_acc + 0.1 * val_gender_acc

    return {
        "loss": val_loss,
        "age_acc": val_age_acc,
        "gender_acc": val_gender_acc,
        "race_acc": val_race_acc,
        "avg_acc": val_avg_acc,
    }


def freeze_backbone(model):
    """Freeze all backbone parameters"""
    for param in model.backbone.parameters():
        param.requires_grad = False
    print("✓ Backbone frozen - only training heads")


def unfreeze_last_blocks(model, num_blocks=2):
    """Unfreeze last N blocks of backbone"""
    for param in model.backbone.layer4.parameters():
        param.requires_grad = True

    if num_blocks >= 2:
        for param in model.backbone.layer3.parameters():
            param.requires_grad = True

    print(
        f"✓ Unfroze last {num_blocks} blocks (layer4"
        + (", layer3" if num_blocks >= 2 else "")
        + ")"
    )


def unfreeze_all_backbone(model):
    """Unfreeze all backbone parameters"""
    for param in model.backbone.parameters():
        param.requires_grad = True
    print("✓ Backbone fully unfrozen")


def create_dataloaders(
    train_dataset: FaceDataset,
    val_dataset: FaceDataset,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders with balanced sampler"""
    train_sampler = make_balanced_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


def get_optimizer_groups(model, backbone_lr, head_lr, weight_decay):
    """
    Create parameter groups with different learning rates and weight decay.
    Best practice: No weight decay for bias and normalization layers (BatchNorm, LayerNorm).
    """
    backbone_decay = []
    backbone_no_decay = []
    head_decay = []
    head_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # No weight decay for bias and normalization layers
        if (
            len(param.shape) == 1
            or name.endswith(".bias")
            or "bn" in name
            or "norm" in name
        ):
            if name.startswith("backbone."):
                backbone_no_decay.append(param)
            else:
                head_no_decay.append(param)
        else:
            if name.startswith("backbone."):
                backbone_decay.append(param)
            else:
                head_decay.append(param)

    return [
        {"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
    ]


def main():
    config = get_config()
    os.makedirs(config.training.save_dir, exist_ok=True)
    set_seed(config.SEED)

    device = get_device(config.training.device)

    train_transform = get_train_transform(config.transforms)
    val_transform = get_val_transform(config.transforms)

    print("=" * 80)
    print("MULTI-TASK AGR TRAINING - 3-PHASE STRATEGY")
    print("=" * 80)
    print("Phase 1: Freeze backbone, train heads only (warm-up)")
    print("Phase 2: Unfreeze last 2 blocks, fine-tune")
    print("Phase 3: Unfreeze all, full fine-tune with small LR")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("Loading datasets...")
    print("=" * 80)

    train_dataset = FaceDataset(
        csv_path=config.data.train_csv,
        transform=train_transform,
    )

    val_dataset = FaceDataset(
        csv_path=config.data.val_csv,
        transform=val_transform,
    )

    num_classes = train_dataset.get_num_classes()
    config.model.num_age_classes = num_classes["age"]
    config.model.num_gender_classes = num_classes["gender"]
    config.model.num_race_classes = num_classes["race"]

    print(f"\n✓ Number of classes:")
    print(f"  Age: {config.model.num_age_classes}")
    print(f"  Gender: {config.model.num_gender_classes}")
    print(f"  Race: {config.model.num_race_classes}")

    class_weights = compute_class_weights(train_dataset, device)

    train_loader, val_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        config.training.batch_size,
        config.training.num_workers,
    )

    print(f"\n✓ Train samples: {len(train_dataset)}")
    print(f"✓ Val samples: {len(val_dataset)}")
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")

    # Build model
    print("\n" + "=" * 80)
    print("Building model...")
    print("=" * 80)

    backbone = build_backbone(
        name=config.model.backbone_name,
        embedding_size=config.model.embedding_size,
        dropout=config.model.dropout_prob,
        fp16=config.training.use_amp,
    )

    # Load pretrained weights if available
    if os.path.exists(config.model.pretrained_weights):
        print(f"Loading pretrained weights from {config.model.pretrained_weights}")
        state_dict = torch.load(config.model.pretrained_weights, map_location=device)
        missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
        print(f"✓ Loaded pretrained weights successfully")
        if missing:
            print(f"  Missing keys: {len(missing)}")
        if unexpected:
            print(f"  Unexpected keys: {len(unexpected)}")
    else:
        print(f"⚠️ Pretrained weights not found at {config.model.pretrained_weights}")
        print("  Training from scratch...")

    model = AGRModel(
        backbone=backbone,
        embedding_size=config.model.embedding_size,
        num_age_classes=config.model.num_age_classes,
        num_gender_classes=config.model.num_gender_classes,
        num_race_classes=config.model.num_race_classes,
        dropout=config.model.dropout_prob,
    ).to(device)

    # Count parameters
    params = count_parameters(model)
    backbone_params = count_parameters(model.backbone)

    print(f"\n✓ AGRModel created successfully")
    print(f"  Total parameters: {params['total']:,}")
    print(f"  Trainable parameters: {params['trainable']:,}")
    print(f"  Backbone parameters: {backbone_params['total']:,}")

    # ========================================================================
    # PHASE 1: FREEZE BACKBONE - TRAIN HEADS ONLY
    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 1: WARM-UP HEADS (Backbone Frozen)")
    print("=" * 80)

    freeze_backbone(model)

    # Phase 1 optimizer - only head parameters with proper weight decay separation
    head_decay = []
    head_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Skip backbone parameters (they are frozen anyway)
        if name.startswith("backbone."):
            continue

        # No weight decay for bias and normalization layers
        if (
            len(param.shape) == 1
            or name.endswith(".bias")
            or "bn" in name
            or "norm" in name
        ):
            head_no_decay.append(param)
        else:
            head_decay.append(param)

    phase1_optimizer = optim.SGD(
        [
            {
                "params": head_decay,
                "lr": config.training.phase1_head_lr,
                "weight_decay": config.training.weight_decay,
            },
            {
                "params": head_no_decay,
                "lr": config.training.phase1_head_lr,
                "weight_decay": 0.0,
            },
        ],
        momentum=config.training.momentum,
    )

    phase1_scheduler = CosineAnnealingLR(
        phase1_optimizer,
        T_max=config.training.phase1_epochs,
        eta_min=config.training.phase1_min_lr,
    )

    # Multi-task loss with class weights
    criterion_age = nn.CrossEntropyLoss(
        weight=class_weights["age"], label_smoothing=config.training.label_smoothing
    )
    criterion_gender = nn.CrossEntropyLoss(
        weight=class_weights["gender"], label_smoothing=config.training.label_smoothing
    )
    criterion_race = nn.CrossEntropyLoss(
        weight=class_weights["race"], label_smoothing=config.training.label_smoothing
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=config.training.use_amp and torch.cuda.is_available()
    )

    print(
        f"✓ Optimizer: SGD (head_lr={config.training.phase1_head_lr}, momentum={config.training.momentum})"
    )
    print(
        f"✓ Scheduler: {config.training.phase1_scheduler} (T_max={config.training.phase1_epochs}, eta_min={config.training.phase1_min_lr})"
    )
    print(f"✓ Loss: Multi-task CrossEntropyLoss with class weights")
    print(f"✓ Training for {config.training.phase1_epochs} epochs")

    history = {
        "train_loss": [],
        "train_age_acc": [],
        "train_gender_acc": [],
        "train_race_acc": [],
        "train_avg_acc": [],
        "val_loss": [],
        "val_age_acc": [],
        "val_gender_acc": [],
        "val_race_acc": [],
        "val_avg_acc": [],
        "lr": [],
        "phase": [],
    }

    best_val_acc = 0.0

    for epoch in range(config.training.phase1_epochs):
        start_time = time.time()

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=phase1_optimizer,
            criterion_age=criterion_age,
            criterion_gender=criterion_gender,
            criterion_race=criterion_race,
            device=device,
            epoch=epoch,
            num_epochs=config.training.phase1_epochs,
            scaler=scaler,
            max_grad_norm=config.training.max_grad_norm,
        )

        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            criterion_age=criterion_age,
            criterion_gender=criterion_gender,
            criterion_race=criterion_race,
            device=device,
        )

        current_lr = phase1_optimizer.param_groups[0]["lr"]
        phase1_scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["train_age_acc"].append(train_metrics["age_acc"])
        history["train_gender_acc"].append(train_metrics["gender_acc"])
        history["train_race_acc"].append(train_metrics["race_acc"])
        history["train_avg_acc"].append(train_metrics["avg_acc"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_age_acc"].append(val_metrics["age_acc"])
        history["val_gender_acc"].append(val_metrics["gender_acc"])
        history["val_race_acc"].append(val_metrics["race_acc"])
        history["val_avg_acc"].append(val_metrics["avg_acc"])
        history["lr"].append(current_lr)
        history["phase"].append("phase1")

        epoch_time = time.time() - start_time
        print(
            f"\n[Phase 1] Epoch {epoch+1}/{config.training.phase1_epochs} - {format_time(epoch_time)}"
        )
        print(
            f"  Train Loss: {train_metrics['loss']:.4f} | Avg Acc: {train_metrics['avg_acc']:.2f}%"
        )
        print(
            f"    Age: {train_metrics['age_acc']:.2f}% | Gender: {train_metrics['gender_acc']:.2f}% | Race: {train_metrics['race_acc']:.2f}%"
        )
        print(
            f"  Val Loss:   {val_metrics['loss']:.4f} | Avg Acc: {val_metrics['avg_acc']:.2f}%"
        )
        print(
            f"    Age: {val_metrics['age_acc']:.2f}% | Gender: {val_metrics['gender_acc']:.2f}% | Race: {val_metrics['race_acc']:.2f}%"
        )
        print(f"  LR: {current_lr:.6f}")

        if val_metrics["avg_acc"] > best_val_acc:
            best_val_acc = val_metrics["avg_acc"]
            save_checkpoint(
                model,
                phase1_optimizer,
                epoch,
                val_metrics["avg_acc"],
                os.path.join(config.training.save_dir, "phase1_best.pth"),
            )
            print(
                f"  ✓ Phase 1 best model saved! (Avg Acc: {val_metrics['avg_acc']:.2f}%)"
            )

        print("-" * 80)

    # ========================================================================
    # PHASE 2: UNFREEZE LAST 2 BLOCKS
    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 2: FINE-TUNE LAST 2 BLOCKS (layer3 + layer4)")
    print("=" * 80)

    phase1_checkpoint_path = os.path.join(config.training.save_dir, "phase1_best.pth")
    print(f"\n📥 Loading best Phase 1 checkpoint...")
    load_model(
        checkpoint_path=phase1_checkpoint_path,
        model=model,
        optimizer=None,
        device=device,
    )

    unfreeze_last_blocks(model, num_blocks=2)

    phase2_optimizer = optim.SGD(
        get_optimizer_groups(
            model,
            backbone_lr=config.training.phase2_backbone_lr,
            head_lr=config.training.phase2_head_lr,
            weight_decay=config.training.weight_decay,
        ),
        momentum=config.training.momentum,
    )

    phase2_scheduler = MultiStepLR(
        phase2_optimizer,
        milestones=config.training.phase2_milestones,
        gamma=config.training.phase2_gamma,
    )

    print(
        f"✓ Optimizer: SGD (backbone_lr={config.training.phase2_backbone_lr}, head_lr={config.training.phase2_head_lr}, momentum={config.training.momentum})"
    )
    print(
        f"✓ Scheduler: {config.training.phase2_scheduler} (milestones={config.training.phase2_milestones}, gamma={config.training.phase2_gamma})"
    )
    print(f"✓ Training for {config.training.phase2_epochs} epochs")

    patience = 0

    for epoch in range(config.training.phase2_epochs):
        start_time = time.time()

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=phase2_optimizer,
            criterion_age=criterion_age,
            criterion_gender=criterion_gender,
            criterion_race=criterion_race,
            device=device,
            epoch=epoch,
            num_epochs=config.training.phase2_epochs,
            scaler=scaler,
            max_grad_norm=config.training.max_grad_norm,
        )

        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            criterion_age=criterion_age,
            criterion_gender=criterion_gender,
            criterion_race=criterion_race,
            device=device,
        )

        current_lr_backbone = phase2_optimizer.param_groups[0]["lr"]
        current_lr_head = phase2_optimizer.param_groups[2]["lr"]
        phase2_scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["train_age_acc"].append(train_metrics["age_acc"])
        history["train_gender_acc"].append(train_metrics["gender_acc"])
        history["train_race_acc"].append(train_metrics["race_acc"])
        history["train_avg_acc"].append(train_metrics["avg_acc"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_age_acc"].append(val_metrics["age_acc"])
        history["val_gender_acc"].append(val_metrics["gender_acc"])
        history["val_race_acc"].append(val_metrics["race_acc"])
        history["val_avg_acc"].append(val_metrics["avg_acc"])
        history["lr"].append(current_lr_backbone)
        history["phase"].append("phase2")

        epoch_time = time.time() - start_time
        print(
            f"\n[Phase 2] Epoch {epoch+1}/{config.training.phase2_epochs} - {format_time(epoch_time)}"
        )
        print(
            f"  Train Loss: {train_metrics['loss']:.4f} | Avg Acc: {train_metrics['avg_acc']:.2f}%"
        )
        print(
            f"    Age: {train_metrics['age_acc']:.2f}% | Gender: {train_metrics['gender_acc']:.2f}% | Race: {train_metrics['race_acc']:.2f}%"
        )
        print(
            f"  Val Loss:   {val_metrics['loss']:.4f} | Avg Acc: {val_metrics['avg_acc']:.2f}%"
        )
        print(
            f"    Age: {val_metrics['age_acc']:.2f}% | Gender: {val_metrics['gender_acc']:.2f}% | Race: {val_metrics['race_acc']:.2f}%"
        )
        print(f"  LR: backbone={current_lr_backbone:.6f}, head={current_lr_head:.6f}")

        if val_metrics["avg_acc"] > best_val_acc:
            best_val_acc = val_metrics["avg_acc"]
            patience = 0
            save_checkpoint(
                model,
                phase2_optimizer,
                epoch,
                val_metrics["avg_acc"],
                os.path.join(config.training.save_dir, "phase2_best.pth"),
            )
            print(
                f"  ✓ Phase 2 best model saved! (Avg Acc: {val_metrics['avg_acc']:.2f}%)"
            )
        else:
            patience += 1
            print(f"  ⚠️ No improvement ({patience}/{config.training.phase2_patience})")

        if patience >= config.training.phase2_patience:
            print(f"\n🛑 Early stopping in Phase 2 after {epoch+1} epochs")
            break

        print("-" * 80)

    # ========================================================================
    # PHASE 3: FULL FINE-TUNE WITH VERY SMALL LR
    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 3: FULL FINE-TUNE (All layers with very small LR)")
    print("=" * 80)

    phase2_checkpoint_path = os.path.join(config.training.save_dir, "phase2_best.pth")
    print(f"\n📥 Loading best Phase 2 checkpoint...")
    load_model(
        checkpoint_path=phase2_checkpoint_path,
        model=model,
        optimizer=None,
        device=device,
    )
    unfreeze_all_backbone(model)

    phase3_optimizer = optim.SGD(
        get_optimizer_groups(
            model,
            backbone_lr=config.training.phase3_backbone_lr,
            head_lr=config.training.phase3_head_lr,
            weight_decay=config.training.weight_decay,
        ),
        momentum=config.training.momentum,
    )

    phase3_scheduler = CosineAnnealingLR(
        phase3_optimizer,
        T_max=config.training.phase3_epochs,
        eta_min=config.training.phase3_min_lr,
    )

    print(
        f"✓ Optimizer: SGD (backbone_lr={config.training.phase3_backbone_lr}, head_lr={config.training.phase3_head_lr}, momentum={config.training.momentum})"
    )
    print(
        f"✓ Scheduler: {config.training.phase3_scheduler} (T_max={config.training.phase3_epochs}, eta_min={config.training.phase3_min_lr})"
    )
    print(f"✓ Training for {config.training.phase3_epochs} epochs")

    patience = 0

    for epoch in range(config.training.phase3_epochs):
        start_time = time.time()

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=phase3_optimizer,
            criterion_age=criterion_age,
            criterion_gender=criterion_gender,
            criterion_race=criterion_race,
            device=device,
            epoch=epoch,
            num_epochs=config.training.phase3_epochs,
            scaler=scaler,
            max_grad_norm=config.training.max_grad_norm,
        )

        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            criterion_age=criterion_age,
            criterion_gender=criterion_gender,
            criterion_race=criterion_race,
            device=device,
        )

        current_lr_backbone = phase3_optimizer.param_groups[0]["lr"]
        current_lr_head = phase3_optimizer.param_groups[2]["lr"]
        phase3_scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["train_age_acc"].append(train_metrics["age_acc"])
        history["train_gender_acc"].append(train_metrics["gender_acc"])
        history["train_race_acc"].append(train_metrics["race_acc"])
        history["train_avg_acc"].append(train_metrics["avg_acc"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_age_acc"].append(val_metrics["age_acc"])
        history["val_gender_acc"].append(val_metrics["gender_acc"])
        history["val_race_acc"].append(val_metrics["race_acc"])
        history["val_avg_acc"].append(val_metrics["avg_acc"])
        history["lr"].append(current_lr_backbone)
        history["phase"].append("phase3")

        epoch_time = time.time() - start_time
        print(
            f"\n[Phase 3] Epoch {epoch+1}/{config.training.phase3_epochs} - {format_time(epoch_time)}"
        )
        print(
            f"  Train Loss: {train_metrics['loss']:.4f} | Avg Acc: {train_metrics['avg_acc']:.2f}%"
        )
        print(
            f"    Age: {train_metrics['age_acc']:.2f}% | Gender: {train_metrics['gender_acc']:.2f}% | Race: {train_metrics['race_acc']:.2f}%"
        )
        print(
            f"  Val Loss:   {val_metrics['loss']:.4f} | Avg Acc: {val_metrics['avg_acc']:.2f}%"
        )
        print(
            f"    Age: {val_metrics['age_acc']:.2f}% | Gender: {val_metrics['gender_acc']:.2f}% | Race: {val_metrics['race_acc']:.2f}%"
        )
        print(f"  LR: backbone={current_lr_backbone:.6f}, head={current_lr_head:.6f}")

        if val_metrics["avg_acc"] > best_val_acc:
            best_val_acc = val_metrics["avg_acc"]
            patience = 0
            save_checkpoint(
                model,
                phase3_optimizer,
                epoch,
                val_metrics["avg_acc"],
                os.path.join(config.training.save_dir, "phase3_best.pth"),
            )
            print(
                f"  ✓ Phase 3 best model saved! (Avg Acc: {val_metrics['avg_acc']:.2f}%)"
            )
        else:
            patience += 1
            print(f"  ⚠️ No improvement ({patience}/{config.training.phase3_patience})")

        if patience >= config.training.phase3_patience:
            print(f"\n🛑 Early stopping in Phase 3 after {epoch+1} epochs")
            break

        print("-" * 80)

    print("\n" + "=" * 80)
    print("3-PHASE MULTI-TASK TRAINING COMPLETED!")
    print(f"Best Validation Accuracy (Average): {best_val_acc:.2f}%")
    print("=" * 80)
    print(f"Phase 1 (Frozen backbone): {config.training.phase1_epochs} epochs")
    print(f"Phase 2 (Last 2 blocks): up to {config.training.phase2_epochs} epochs")
    print(f"Phase 3 (Full fine-tune): up to {config.training.phase3_epochs} epochs")
    print(f"Total epochs trained: {len(history['train_loss'])}")
    print("=" * 80)

    save_training_history(
        history, os.path.join(config.training.save_dir, "training_history.json")
    )

    return model, history


if __name__ == "__main__":
    main()
