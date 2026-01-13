"""
Data augmentation and transformations for FairFace AGR
"""

from torchvision import transforms
from ..config.iresnet_config import TransformConfig


import torchvision.transforms as transforms


def get_train_transform(config: TransformConfig) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            # --- Geometry ---
            transforms.RandomHorizontalFlip(p=config.horizontal_flip_prob),
            transforms.RandomRotation(degrees=config.rotation_degrees),
            transforms.RandomAffine(
                degrees=0,
                translate=config.translate,
                scale=(0.95, 1.05),  # ideally: config.scale
            ),
            # --- Color jitter ---
            transforms.ColorJitter(
                brightness=config.brightness,
                contrast=config.contrast,
                saturation=config.saturation,
                hue=config.hue,
            ),
            # --- Blur (more robust if kernel in {3,5}) ---
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=config.gaussian_blur_kernel)],
                p=config.gaussian_blur_prob,
            ),
            # --- Stylization ---
            transforms.RandomPosterize(
                bits=config.posterize_bits,
                p=config.posterize_prob,
            ),
            transforms.RandomAutocontrast(p=config.autocontrast_prob),
            # --- To tensor ---
            transforms.ToTensor(),
            # --- Occlusion BEFORE Normalize ---
            transforms.RandomErasing(
                p=config.random_erasing_prob,
                scale=(0.02, 0.12),
                ratio=(0.5, 2.0),
            ),
            # --- Normalize ---
            transforms.Normalize(
                mean=list(config.mean),
                std=list(config.std),
            ),
        ]
    )


def get_val_transform(config: TransformConfig) -> transforms.Compose:
    """
    Validation/test transformation pipeline
    """
    return transforms.Compose(
        [
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(config.mean), std=list(config.std)),
        ]
    )
