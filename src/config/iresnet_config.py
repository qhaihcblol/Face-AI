import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DataConfig:
    """Data configuration"""

    data_root: str = "dataset"  # Root directory
    train_csv: str = "train.csv"  # Subfolder names
    val_csv: str = "val.csv"
    test_csv: str = "test.csv"
    label_mapping_csv: str = "label_mapping.csv"

    def get_train_path(self) -> str:
        return os.path.join(self.data_root, "train")

    def get_val_path(self) -> str:
        return os.path.join(self.data_root, "val")

    def get_test_path(self) -> str:
        return os.path.join(self.data_root, "test")


@dataclass
class ModelConfig:
    """Model configuration"""

    backbone_name: str = "iresnet50"
    pretrained_weights: str = "pretrain/iresnet50.pth"
    embedding_size: int = 512
    num_age_classes: int = 9
    num_gender_classes: int = 2
    num_race_classes: int = 7
    dropout_prob: float = 0.3


@dataclass
class TrainingConfig:
    """Training configuration - 3-Phase Fine-tuning"""

    batch_size: int = 128
    num_workers: int = 4
    label_smoothing: float = 0.0
    use_amp: bool = True
    max_grad_norm: float = 5.0
    save_dir: str = "checkpoints"
    device: str = "cuda"

    # Phase 1: Freeze backbone, train head only
    phase1_epochs: int = 15
    phase1_head_lr: float = 0.01
    phase1_scheduler: str = "cosine"
    phase1_min_lr: float = 0.001

    # Phase 2: Unfreeze last 2 blocks
    phase2_epochs: int = 40
    phase2_backbone_lr: float = 0.0005
    phase2_head_lr: float = 0.005
    phase2_scheduler: str = "multistep"
    phase2_milestones: List[int] = field(default_factory=lambda: [15, 25])
    phase2_gamma: float = 0.1
    phase2_patience: int = 10

    # Phase 3: Full fine-tune
    phase3_epochs: int = 25
    phase3_backbone_lr: float = 0.0001
    phase3_head_lr: float = 0.001
    phase3_scheduler: str = "cosine"
    phase3_min_lr: float = 1e-6
    phase3_patience: int = 10

    momentum: float = 0.9
    weight_decay: float = 5e-4


@dataclass
class TransformConfig:
    """Optimized data augmentation for FairFace AGR classification"""

    IMAGE_SIZE: int = 112

    # Geometry (conservative for cropped faces)
    horizontal_flip_prob: float = 0.5
    rotation_degrees: int = 8
    translate: Tuple[float, float] = (0.03, 0.03)

    # Color jitter (minimal to preserve skin tone for race)
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.03
    hue: float = 0.01

    # Blur
    gaussian_blur_prob: float = 0.08
    gaussian_blur_kernel: int = 3

    # Stylization
    posterize_prob: float = 0.05
    posterize_bits: int = 6
    autocontrast_prob: float = 0.05

    # Occlusion
    random_erasing_prob: float = 0.12

    # Normalize
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)


@dataclass
class Config:
    """Main configuration"""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    transforms: TransformConfig = field(default_factory=TransformConfig)
    SEED: int = 42

    def __post_init__(self):
        os.makedirs(self.training.save_dir, exist_ok=True)


def get_config() -> Config:
    config = Config()
    return config
