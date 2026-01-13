import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from ..utils.utils import build_backbone, get_device, load_model

from ..config.iresnet_config import get_config
from ..datasets.dataset import FaceDataset
from ..datasets.transform import get_val_transform
from ..models.iresnet_agrmodel import AGRModel


# Nếu dùng PIL trong FaceDataset / transforms
from PIL import Image


@torch.no_grad()
def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    label_names: dict | None = None,
) -> dict:
    """
    Comprehensive evaluation on test set

    Args:
        model: Trained model
        test_loader: DataLoader for test set
        device: Device to run evaluation on
        label_names: Dictionary mapping label indices to names

    Returns:
        Dictionary containing all metrics
    """
    model.eval()

    # Lists to store predictions and labels
    all_age_preds = []
    all_age_labels = []
    all_gender_preds = []
    all_gender_labels = []
    all_race_preds = []
    all_race_labels = []

    print("=" * 80)
    print("EVALUATING ON TEST SET")
    print("=" * 80)

    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(device)
        age_labels = labels["age"].cpu().numpy()
        gender_labels = labels["gender"].cpu().numpy()
        race_labels = labels["race"].cpu().numpy()

        # Forward pass
        outputs = model(images)

        # Get predictions
        age_preds = outputs["age"].argmax(1).cpu().numpy()
        gender_preds = outputs["gender"].argmax(1).cpu().numpy()
        race_preds = outputs["race"].argmax(1).cpu().numpy()

        # Append to lists
        all_age_preds.extend(age_preds)
        all_age_labels.extend(age_labels)
        all_gender_preds.extend(gender_preds)
        all_gender_labels.extend(gender_labels)
        all_race_preds.extend(race_preds)
        all_race_labels.extend(race_labels)

    # Convert to numpy arrays
    all_age_preds = np.array(all_age_preds)
    all_age_labels = np.array(all_age_labels)
    all_gender_preds = np.array(all_gender_preds)
    all_gender_labels = np.array(all_gender_labels)
    all_race_preds = np.array(all_race_preds)
    all_race_labels = np.array(all_race_labels)

    # ===================== AGE METRICS =====================
    age_accuracy = accuracy_score(all_age_labels, all_age_preds)
    age_precision = precision_score(
        all_age_labels, all_age_preds, average="macro", zero_division=0
    )
    age_recall = recall_score(
        all_age_labels, all_age_preds, average="macro", zero_division=0
    )
    age_f1 = f1_score(all_age_labels, all_age_preds, average="macro", zero_division=0)

    # ===================== GENDER METRICS =====================
    gender_accuracy = accuracy_score(all_gender_labels, all_gender_preds)
    gender_precision = precision_score(
        all_gender_labels, all_gender_preds, average="macro", zero_division=0
    )
    gender_recall = recall_score(
        all_gender_labels, all_gender_preds, average="macro", zero_division=0
    )
    gender_f1 = f1_score(
        all_gender_labels, all_gender_preds, average="macro", zero_division=0
    )

    # ===================== RACE METRICS =====================
    race_accuracy = accuracy_score(all_race_labels, all_race_preds)
    race_precision = precision_score(
        all_race_labels, all_race_preds, average="macro", zero_division=0
    )
    race_recall = recall_score(
        all_race_labels, all_race_preds, average="macro", zero_division=0
    )
    race_f1 = f1_score(
        all_race_labels, all_race_preds, average="macro", zero_division=0
    )

    # ===================== AVERAGE METRICS =====================
    avg_accuracy = (age_accuracy + gender_accuracy + race_accuracy) / 3
    avg_precision = (age_precision + gender_precision + race_precision) / 3
    avg_recall = (age_recall + gender_recall + race_recall) / 3
    avg_f1 = (age_f1 + gender_f1 + race_f1) / 3

    # Print results
    print("\n" + "=" * 80)
    print("TEST SET RESULTS")
    print("=" * 80)
    print(f"\n{'Metric':<20} {'Age':<15} {'Gender':<15} {'Race':<15} {'Average':<15}")
    print("-" * 80)
    print(
        f"{'Accuracy':<20} {age_accuracy*100:>6.2f}%      {gender_accuracy*100:>6.2f}%      {race_accuracy*100:>6.2f}%      {avg_accuracy*100:>6.2f}%"
    )
    print(
        f"{'Precision (Macro)':<20} {age_precision*100:>6.2f}%      {gender_precision*100:>6.2f}%      {race_precision*100:>6.2f}%      {avg_precision*100:>6.2f}%"
    )
    print(
        f"{'Recall (Macro)':<20} {age_recall*100:>6.2f}%      {gender_recall*100:>6.2f}%      {race_recall*100:>6.2f}%      {avg_recall*100:>6.2f}%"
    )
    print(
        f"{'F1-Score (Macro)':<20} {age_f1*100:>6.2f}%      {gender_f1*100:>6.2f}%      {race_f1*100:>6.2f}%      {avg_f1*100:>6.2f}%"
    )
    print("=" * 80)

    # Detailed classification reports
    print("\n" + "=" * 80)
    print("DETAILED CLASSIFICATION REPORT - AGE")
    print("=" * 80)
    print(classification_report(all_age_labels, all_age_preds, zero_division=0))

    print("\n" + "=" * 80)
    print("DETAILED CLASSIFICATION REPORT - GENDER")
    print("=" * 80)
    print(classification_report(all_gender_labels, all_gender_preds, zero_division=0))

    print("\n" + "=" * 80)
    print("DETAILED CLASSIFICATION REPORT - RACE")
    print("=" * 80)
    print(classification_report(all_race_labels, all_race_preds, zero_division=0))

    # Store results
    results = {
        "age": {
            "accuracy": age_accuracy,
            "precision": age_precision,
            "recall": age_recall,
            "f1_score": age_f1,
            "predictions": all_age_preds,
            "labels": all_age_labels,
        },
        "gender": {
            "accuracy": gender_accuracy,
            "precision": gender_precision,
            "recall": gender_recall,
            "f1_score": gender_f1,
            "predictions": all_gender_preds,
            "labels": all_gender_labels,
        },
        "race": {
            "accuracy": race_accuracy,
            "precision": race_precision,
            "recall": race_recall,
            "f1_score": race_f1,
            "predictions": all_race_preds,
            "labels": all_race_labels,
        },
        "average": {
            "accuracy": avg_accuracy,
            "precision": avg_precision,
            "recall": avg_recall,
            "f1_score": avg_f1,
        },
    }

    return results


def plot_confusion_matrices(
    results: dict, figsize=(18, 5), save_path=None, normalize=True
):
    """
    Plot confusion matrices for all three tasks (with percentage normalization)

    Args:
        results: Dictionary from evaluate_test_set function
        figsize: Figure size
        save_path: Path to save the figure (optional)
        normalize: If True, show percentages; if False, show counts
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Age confusion matrix
    age_cm = confusion_matrix(results["age"]["labels"], results["age"]["predictions"])
    if normalize:
        age_cm_norm = age_cm.astype("float") / age_cm.sum(axis=1)[:, np.newaxis] * 100
        sns.heatmap(
            age_cm_norm,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            ax=axes[0],
            cbar=True,
            vmin=0,
            vmax=100,
            cbar_kws={"label": "Percentage (%)"},
        )
    else:
        sns.heatmap(age_cm, annot=True, fmt="d", cmap="Blues", ax=axes[0], cbar=True)
    axes[0].set_title(
        f"Age Classification\nAccuracy: {results['age']['accuracy']*100:.2f}%",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    # Gender confusion matrix
    gender_cm = confusion_matrix(
        results["gender"]["labels"], results["gender"]["predictions"]
    )
    if normalize:
        gender_cm_norm = (
            gender_cm.astype("float") / gender_cm.sum(axis=1)[:, np.newaxis] * 100
        )
        sns.heatmap(
            gender_cm_norm,
            annot=True,
            fmt=".1f",
            cmap="Greens",
            ax=axes[1],
            cbar=True,
            vmin=0,
            vmax=100,
            cbar_kws={"label": "Percentage (%)"},
        )
    else:
        sns.heatmap(
            gender_cm, annot=True, fmt="d", cmap="Greens", ax=axes[1], cbar=True
        )
    axes[1].set_title(
        f"Gender Classification\nAccuracy: {results['gender']['accuracy']*100:.2f}%",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    # Race confusion matrix
    race_cm = confusion_matrix(
        results["race"]["labels"], results["race"]["predictions"]
    )
    if normalize:
        race_cm_norm = (
            race_cm.astype("float") / race_cm.sum(axis=1)[:, np.newaxis] * 100
        )
        sns.heatmap(
            race_cm_norm,
            annot=True,
            fmt=".1f",
            cmap="Oranges",
            ax=axes[2],
            cbar=True,
            vmin=0,
            vmax=100,
            cbar_kws={"label": "Percentage (%)"},
        )
    else:
        sns.heatmap(race_cm, annot=True, fmt="d", cmap="Oranges", ax=axes[2], cbar=True)
    axes[2].set_title(
        f"Race Classification\nAccuracy: {results['race']['accuracy']*100:.2f}%",
        fontsize=12,
        fontweight="bold",
    )
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✓ Confusion matrices saved to {save_path}")

    plt.show()


def plot_metrics_comparison(results: dict, figsize=(12, 6), save_path=None):
    """
    Plot bar chart comparing metrics across tasks

    Args:
        results: Dictionary from evaluate_test_set function
        figsize: Figure size
        save_path: Path to save the figure (optional)
    """
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    tasks = ["Age", "Gender", "Race"]

    data = {
        "Age": [results["age"][m] * 100 for m in metrics],
        "Gender": [results["gender"][m] * 100 for m in metrics],
        "Race": [results["race"][m] * 100 for m in metrics],
    }

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=figsize)

    bars1 = ax.bar(
        x - width, data["Age"], width, label="Age", color="#3498db", alpha=0.8
    )
    bars2 = ax.bar(x, data["Gender"], width, label="Gender", color="#2ecc71", alpha=0.8)
    bars3 = ax.bar(
        x + width, data["Race"], width, label="Race", color="#e74c3c", alpha=0.8
    )

    ax.set_xlabel("Metrics", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=12, fontweight="bold")
    ax.set_title("Performance Comparison Across Tasks", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics])
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim((0, 105))

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✓ Metrics comparison saved to {save_path}")

    plt.show()


# Example usage - uncomment to test
config = get_config()
device = get_device(config.training.device)

# Load test dataset
val_transform = get_val_transform(config.transforms)
test_dataset = FaceDataset(csv_path=config.data.test_csv, transform=val_transform)
test_loader = DataLoader(
    test_dataset,
    batch_size=config.training.batch_size,
    shuffle=False,
    num_workers=config.training.num_workers,
    pin_memory=True,
)

# Load best model
backbone = build_backbone(
    name=config.model.backbone_name,
    embedding_size=config.model.embedding_size,
    dropout=config.model.dropout_prob,
    fp16=config.training.use_amp,
)

model = AGRModel(
    backbone=backbone,
    embedding_size=config.model.embedding_size,
    num_age_classes=config.model.num_age_classes,
    num_gender_classes=config.model.num_gender_classes,
    num_race_classes=config.model.num_race_classes,
    dropout=config.model.dropout_prob,
).to(device)

# Load checkpoint (use best phase checkpoint)
checkpoint_path = os.path.join(config.training.save_dir, "phase3_best.pth")
load_model(checkpoint_path=checkpoint_path, model=model, device=device)

# Evaluate
results = evaluate_test_set(model, test_loader, device)

# Plot results with percentage normalization (default)
plot_confusion_matrices(
    results, normalize=True, save_path="confusion_matrices_percent.png"
)

# Or plot with raw counts
# plot_confusion_matrices(results, normalize=False, save_path="confusion_matrices_count.png")

plot_metrics_comparison(results, save_path="metrics_comparison.png")
