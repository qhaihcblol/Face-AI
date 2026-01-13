# Age, Gender, Race Classification - Source Code Guide

Hướng dẫn sử dụng thư mục `src/` cho dự án phân loại Age, Gender, Race sử dụng IResNet backbone.

## 📁 Cấu trúc thư mục

```
src/
├── config/          # Cấu hình huấn luyện
├── datasets/        # Dataset và data augmentation
├── evaluate/        # Đánh giá model
├── models/          # Kiến trúc model
├── training/        # Script huấn luyện
├── utils/           # Các hàm tiện ích
└── notebook/        # Jupyter notebooks
```

---

## 🚀 Quick Start

### 1. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

**Requirements chính:**

- PyTorch >= 1.9.0
- torchvision
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- tqdm
- Pillow

### 2. Chuẩn bị dữ liệu

Đảm bảo cấu trúc dữ liệu như sau:

```
dataset/
├── train/          # Ảnh training
├── val/            # Ảnh validation
└── test/           # Ảnh test

train.csv           # CSV chứa [path, age, gender, race]
val.csv
test.csv
label_mapping.csv   # Mapping labels
```

**Format CSV:**

```csv
path,age,gender,race
train/image1.jpg,0,1,2
train/image2.jpg,5,0,4
...
```

### 3. Download pretrained weights

Tải IResNet50 pretrained weights và đặt vào:

```
pretrain/
└── iresnet50.pth
```

---

## 📚 Module Details

### 📌 1. Config (`src/config/`)

File cấu hình chính: `iresnet_config.py`

**Các config chính:**

```python
from src.config.iresnet_config import get_config

config = get_config()
# Truy cập:
# - config.data (DataConfig)
# - config.model (ModelConfig)
# - config.training (TrainingConfig)
# - config.phase1, phase2, phase3 (PhaseConfig)
```

**Cấu trúc 3-Phase Training:**

- **Phase 1**: Freeze backbone, train heads only (35 epochs)
- **Phase 2**: Unfreeze backbone, fine-tune all (35 epochs)
- **Phase 3**: Full training with lower LR (30 epochs)

**Chỉnh sửa config:**

```python
config.training.batch_size = 128
config.model.dropout_prob = 0.3
config.phase1.num_epochs = 40
```

---

### 📌 2. Datasets (`src/datasets/`)

#### **FaceDataset** (`dataset.py`)

```python
from src.datasets.dataset import FaceDataset
from src.datasets.transform import get_train_transform, get_val_transform

# Training dataset
train_dataset = FaceDataset(
    csv_path='train.csv',
    transform=get_train_transform()
)

# Validation dataset
val_dataset = FaceDataset(
    csv_path='val.csv',
    transform=get_val_transform()
)
```

**Data Augmentation** (`transform.py`)

- Training: RandomResizedCrop, HorizontalFlip, ColorJitter, Rotation
- Validation: Resize, CenterCrop
- Normalization: ImageNet stats

**Balanced Sampling:**

```python
from src.datasets.dataset import make_balanced_sampler

sampler = make_balanced_sampler(train_dataset, key='age')
train_loader = DataLoader(train_dataset, sampler=sampler, ...)
```

**Class Weights:**

```python
from src.datasets.dataset import compute_class_weights

weights = compute_class_weights(train_dataset, key='race')
```

---

### 📌 3. Models (`src/models/`)

#### **AGRModel** (`iresnet_agrmodel.py`)

Model chính với 3 task heads (Age, Gender, Race)

```python
from src.models.iresnet_agrmodel import AGRModel
from src.utils.utils import build_backbone

# Build backbone
backbone = build_backbone(
    backbone_name='iresnet50',
    pretrained_path='pretrain/iresnet50.pth'
)

# Create model
model = AGRModel(
    backbone=backbone,
    embedding_size=512,
    num_age_classes=9,
    num_gender_classes=2,
    num_race_classes=7,
    dropout_prob=0.3
)
```

**Các thành phần:**

- **SEBlock**: Channel attention mechanism
- **CrossTaskAttention**: Multi-head attention giữa các tasks
- **TaskSpecificHead**: Separate heads cho mỗi task

**Forward pass:**

```python
outputs = model(images)
# outputs = {
#     'age': torch.Tensor (batch, 9),
#     'gender': torch.Tensor (batch, 2),
#     'race': torch.Tensor (batch, 7)
# }
```

---

### 📌 4. Training (`src/training/`)

#### **Script huấn luyện chính** (`train_iresnet.py`)

```python
from src.training.train_iresnet import train_model

# Huấn luyện
train_model(
    config_name='default',    # hoặc tùy chỉnh config
    resume_checkpoint=None,   # path đến checkpoint để resume
    start_phase=1             # bắt đầu từ phase nào
)
```

**3-Phase Training Workflow:**

**Phase 1: Head Training**

```bash
python -m src.training.train_iresnet --phase 1
```

- Freeze backbone
- Train task heads only
- Learning rate: 1e-3
- Epochs: 35

**Phase 2: Fine-tuning**

```bash
python -m src.training.train_iresnet --phase 2
```

- Unfreeze backbone
- Fine-tune toàn bộ model
- Learning rate: 5e-5
- Epochs: 35

**Phase 3: Full Training**

```bash
python -m src.training.train_iresnet --phase 3
```

- Train với LR thấp hơn
- Learning rate: 1e-5
- Epochs: 30

**Task Weights:**

- Age: 3.0 (quan trọng nhất)
- Gender: 1.0
- Race: 2.0

**Checkpoints được lưu tại:**

```
checkpoints/{save_name}/
├── phase1_best.pth
├── phase2_best.pth
├── phase3_best.pth
└── training_history.json
```

---

### 📌 5. Evaluation (`src/evaluate/`)

#### **Đánh giá model** (`evaluate_iresnet.py`)

```python
from src.evaluate.evaluate_iresnet import evaluate_test_set

# Load model
model = load_model(checkpoint_path)

# Evaluate
metrics = evaluate_test_set(
    model=model,
    test_loader=test_loader,
    device=device,
    label_names=label_mapping
)

# Metrics trả về:
# {
#     'age': {'accuracy', 'precision', 'recall', 'f1', ...},
#     'gender': {...},
#     'race': {...},
#     'overall': {...}
# }
```

**Visualizations:**

```python
from src.evaluate.evaluate_iresnet import plot_confusion_matrix

plot_confusion_matrix(
    y_true, y_pred,
    class_names=['0-2', '3-9', '10-19', ...],
    save_path='confusion_matrix.png'
)
```

---

### 📌 6. Utils (`src/utils/`)

#### **Utility functions** (`utils.py`)

**Device management:**

```python
from src.utils.utils import get_device, set_seed

device = get_device()  # Tự động chọn cuda/cpu
set_seed(42)           # Reproducibility
```

**Model utilities:**

```python
from src.utils.utils import (
    build_backbone,
    count_parameters,
    save_checkpoint,
    load_model
)

# Build backbone
backbone = build_backbone('iresnet50', 'pretrain/iresnet50.pth')

# Count parameters
total, trainable = count_parameters(model)

# Save checkpoint
save_checkpoint(model, optimizer, epoch, save_path)

# Load model
model = load_model(checkpoint_path, device)
```

**Training history:**

```python
from src.utils.utils import save_training_history

save_training_history(history, save_path='training_history.json')
```

---

## 🎯 Ví dụ sử dụng đầy đủ

### Training từ đầu

```python
import torch
from torch.utils.data import DataLoader

from src.config.iresnet_config import get_config
from src.datasets.dataset import FaceDataset
from src.datasets.transform import get_train_transform, get_val_transform
from src.models.iresnet_agrmodel import AGRModel
from src.utils.utils import build_backbone, get_device
from src.training.train_iresnet import train_model

# 1. Load config
config = get_config()

# 2. Setup device
device = get_device()
print(f"Using device: {device}")

# 3. Create datasets
train_dataset = FaceDataset('train.csv', get_train_transform())
val_dataset = FaceDataset('val.csv', get_val_transform())

# 4. Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=config.training.batch_size,
    shuffle=True,
    num_workers=config.training.num_workers
)

val_loader = DataLoader(
    val_dataset,
    batch_size=config.training.batch_size,
    shuffle=False,
    num_workers=config.training.num_workers
)

# 5. Build model
backbone = build_backbone(
    config.model.backbone_name,
    config.model.pretrained_weights
)

model = AGRModel(
    backbone=backbone,
    embedding_size=config.model.embedding_size,
    num_age_classes=config.model.num_age_classes,
    num_gender_classes=config.model.num_gender_classes,
    num_race_classes=config.model.num_race_classes,
    dropout_prob=config.model.dropout_prob
).to(device)

# 6. Train (3 phases)
train_model(
    config_name='default',
    resume_checkpoint=None,
    start_phase=1
)
```

### Inference

```python
import torch
from PIL import Image
from src.datasets.transform import get_val_transform
from src.utils.utils import load_model

# Load model
model = load_model('checkpoints/iresnet50/phase3_best.pth')
model.eval()

# Load và preprocess image
transform = get_val_transform()
image = Image.open('test_image.jpg').convert('RGB')
image_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    outputs = model(image_tensor)

    age_pred = outputs['age'].argmax(dim=1).item()
    gender_pred = outputs['gender'].argmax(dim=1).item()
    race_pred = outputs['race'].argmax(dim=1).item()

print(f"Age: {age_pred}, Gender: {gender_pred}, Race: {race_pred}")
```

---

## 🔧 Tùy chỉnh nâng cao

### Thay đổi backbone

```python
# Trong config hoặc code
config.model.backbone_name = 'iresnet100'  # iresnet18, 34, 50, 100, 200
config.model.pretrained_weights = 'pretrain/iresnet100.pth'
```

### Custom transforms

```python
from torchvision import transforms

custom_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

### Thay đổi task weights

```python
# Trong train_iresnet.py
TASK_WEIGHTS = {
    'age': 4.0,      # Tăng weight cho age
    'gender': 1.0,
    'race': 1.5
}
```

---

## 📊 Monitoring Training

Theo dõi training qua `training_history.json`:

```json
{
  "phase1": {
    "train_loss": [...],
    "val_loss": [...],
    "age_acc": [...],
    "gender_acc": [...],
    "race_acc": [...]
  },
  "phase2": {...},
  "phase3": {...}
}
```

---

## 🐛 Troubleshooting

### Out of Memory

```python
# Giảm batch size
config.training.batch_size = 64

# Tắt AMP nếu cần
config.training.use_amp = False
```

### Overfitting

```python
# Tăng dropout
config.model.dropout_prob = 0.5

# Tăng data augmentation
# Sửa trong src/datasets/transform.py
```

### Slow training

```python
# Tăng num_workers
config.training.num_workers = 8

# Sử dụng AMP
config.training.use_amp = True
```

---

## 📝 Notes

- Luôn resume từ checkpoint tốt nhất của phase trước
- Sử dụng balanced sampling cho classes không cân bằng
- Monitor validation loss để tránh overfitting
- Checkpoint mỗi epoch và giữ best model

---

## 📧 Support

Nếu có vấn đề, hãy kiểm tra:

1. Cấu trúc dataset có đúng không
2. CSV files có đủ columns không
3. Pretrained weights có tồn tại không
4. Config có hợp lý với GPU của bạn không

---

**Happy Training! 🚀**
