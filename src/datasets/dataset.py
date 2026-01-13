from pathlib import Path
from collections import Counter
from typing import Dict

import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from PIL import Image


class FaceDataset(Dataset):
    """
    Multi-task dataset for Age, Gender, Race classification.

    Args:
        csv_path: Path to CSV file with columns [path, age, gender, race]
        transform: Torchvision transforms to apply
    """

    def __init__(self, csv_path: str, transform=None):
        self.csv_path = csv_path
        self.transform = transform

        df = pd.read_csv(csv_path)

        required_cols = ["path", "age", "gender", "race"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"CSV must contain column: {col}")

        base = Path(csv_path).parent
        df["path"] = df["path"].apply(lambda p: str((base / p).resolve()))
        df = df[df["path"].apply(lambda p: Path(p).is_file())].reset_index(drop=True)

        self.data = df

        print(f"[FaceDataset] Loaded {len(self.data)} samples.")
        self._print_distribution()

    def _print_distribution(self):
        print("\n[Label Distribution]")
        for col in ["age", "gender", "race"]:
            ctr = Counter(self.data[col])
            print(f"- {col}:")
            for k, v in sorted(ctr.items()):
                print(f"    {k}: {v}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = row.path

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"[Warning] Failed to load {img_path}: {e}")
            img = Image.new("RGB", (112, 112), color=(0, 0, 0))

        if self.transform:
            img = self.transform(img)

        labels = {
            "age": torch.tensor(row.age, dtype=torch.long),
            "gender": torch.tensor(row.gender, dtype=torch.long),
            "race": torch.tensor(row.race, dtype=torch.long),
        }

        return img, labels

    def get_num_classes(self) -> Dict[str, int]:
        return {
            "age": self.data.age.nunique(),
            "gender": self.data.gender.nunique(),
            "race": self.data.race.nunique(),
        }


def make_balanced_sampler(dataset: FaceDataset):
    """
    Simple balanced sampler:
        - Age weight strongest
        - Race moderate
        - Gender minimal
    """
    df = dataset.data

    age_freq = df["age"].value_counts()
    gender_freq = df["gender"].value_counts()
    race_freq = df["race"].value_counts()

    w_age = 1.0 / age_freq
    w_gender = 1.0 / gender_freq
    w_race = 1.0 / race_freq

    w_age /= w_age.sum()
    w_gender /= w_gender.sum()
    w_race /= w_race.sum()

    age_w = df["age"].map(w_age).to_numpy()
    gender_w = df["gender"].map(w_gender).to_numpy()
    race_w = df["race"].map(w_race).to_numpy()

    weights = 0.7 * age_w + 0.2 * race_w + 0.1 * gender_w
    weights_tensor = torch.DoubleTensor(weights)

    print("\n[Balanced Sampler]")
    print(f"  Weight range: {weights_tensor.min():.4f} – {weights_tensor.max():.4f}")
    print(f"  Ratio: {weights_tensor.max() / weights_tensor.min():.2f}x")

    return WeightedRandomSampler(
        weights=weights_tensor.tolist(),
        num_samples=len(weights),
        replacement=True,
    )


def compute_class_weights(dataset: FaceDataset, device: torch.device):
    """
    Simple class weights based on inverse frequency.
    No boosting to avoid instability.
    """
    df = dataset.data

    age_counts = df["age"].value_counts().sort_index().to_numpy()
    age_w = 1.0 / age_counts
    age_w = age_w / age_w.sum() * len(age_counts)
    age_w = torch.tensor(age_w, dtype=torch.float32, device=device)

    gender_counts = df["gender"].value_counts().sort_index().to_numpy()
    gender_w = 1.0 / gender_counts
    gender_w = gender_w / gender_w.sum() * len(gender_counts)
    gender_w = torch.tensor(gender_w, dtype=torch.float32, device=device)

    race_counts = df["race"].value_counts().sort_index().to_numpy()
    race_w = 1.0 / race_counts
    race_w = race_w / race_w.sum() * len(race_counts)
    race_w = torch.tensor(race_w, dtype=torch.float32, device=device)

    print("\n[Class Weights]")
    print("Age:", age_w.cpu().numpy())
    print("Gender:", gender_w.cpu().numpy())
    print("Race:", race_w.cpu().numpy())

    return {
        "age": age_w,
        "gender": gender_w,
        "race": race_w,
    }
