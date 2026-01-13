import torch
import torch.nn as nn
import torch.nn.functional as F


# ===============================
# 1. Squeeze-and-Excitation Block
# ===============================
class SEBlock(nn.Module):
    """Channel attention mechanism optimized for IResNet embeddings"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 32), bias=False),
            nn.PReLU(),  # Use PReLU to match IResNet activation
            nn.Linear(max(channels // reduction, 32), channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c = x.shape
        y = self.fc(x)
        return x * y


# ===============================
# 2. Cross-Task Attention Module
# ===============================
class CrossTaskAttention(nn.Module):
    """
    Lightweight cross-task attention for 512-dim IResNet embeddings.
    Age, Gender, Race tasks share information for better learning.
    """

    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.scale = self.head_dim**-0.5

    def forward(self, task_features):
        """
        Args:
            task_features: [num_tasks, batch_size, embed_dim]
        Returns:
            attended_features: [num_tasks, batch_size, embed_dim]
        """
        num_tasks, batch_size, embed_dim = task_features.shape

        # Multi-head projections
        Q = self.q_proj(task_features)
        K = self.k_proj(task_features)
        V = self.v_proj(task_features)

        # Reshape to [num_tasks, B, num_heads, head_dim]
        Q = Q.reshape(num_tasks, batch_size, self.num_heads, self.head_dim)
        K = K.reshape(num_tasks, batch_size, self.num_heads, self.head_dim)
        V = V.reshape(num_tasks, batch_size, self.num_heads, self.head_dim)

        # Transpose to [B, num_heads, num_tasks, head_dim]
        Q = Q.permute(1, 2, 0, 3)
        K = K.permute(1, 2, 0, 3)
        V = V.permute(1, 2, 0, 3)

        # Attention scores: [B, num_heads, num_tasks, num_tasks]
        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        # Apply attention: [B, num_heads, num_tasks, head_dim]
        out = attn @ V

        # Reshape back: [num_tasks, B, embed_dim]
        out = out.permute(2, 0, 1, 3).reshape(num_tasks, batch_size, embed_dim)

        return self.out_proj(out)


# ===============================
# 3. Task-Specific Expert Module
# ===============================
class TaskExpert(nn.Module):
    """
    Adaptive expert network for each task with complexity scaling.
    Uses PReLU activation to match IResNet backbone style.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.3):
        super().__init__()

        # Input projection with SE attention
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            SEBlock(hidden_dim, reduction=8),
        )

        # Residual blocks
        self.residual_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.PReLU(),
                    nn.Dropout(dropout * 0.5),
                )
                for _ in range(num_layers)
            ]
        )

        # Output classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x):
        # Input projection with attention
        out = self.input_proj(x)

        # Residual blocks for deeper learning
        for block in self.residual_blocks:
            out = out + block(out)

        # Final classification
        return self.classifier(out)


# ===============================
# 4. Advanced AGR Model for IResNet
# ===============================
class AdvancedAGRModel(nn.Module):
    """
    Multi-task AGR model optimized for IResNet50 (512-dim embeddings).

    Architecture:
    - Shared feature enhancement with SE attention
    - Cross-task attention for task correlation learning
    - Task-specific experts scaled by task difficulty:
      * Age (hardest): Deeper network with 512 hidden dims, 3 residual layers
      * Race (medium): Medium network with 384 hidden dims, 2 residual layers
      * Gender (easiest): Lighter network with 256 hidden dims, 1 residual layer
    """

    def __init__(
        self,
        backbone,
        num_age_classes=9,
        num_gender_classes=2,
        num_race_classes=7,
        dropout=0.0,
        use_cross_attention=True,
    ):
        super().__init__()

        self.backbone = backbone

        # IResNet50 outputs 512-dim embeddings (not 2048 like ResNet50)
        embed_dim = 512
        self.use_cross_attention = use_cross_attention

        # ===== Shared feature enhancement =====
        # Project 512 -> 768 -> 512 for richer features
        self.shared_fc = nn.Sequential(
            nn.Linear(embed_dim, 768),
            nn.BatchNorm1d(768),
            nn.PReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(768, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.PReLU(),
            SEBlock(embed_dim, reduction=16),
        )

        # ===== Cross-task attention =====
        if use_cross_attention:
            self.cross_attention = CrossTaskAttention(embed_dim, num_heads=8)
            self.task_norm = nn.LayerNorm(embed_dim)

        # ===== Task-specific experts (scaled by difficulty) =====

        # Age: HARDEST (9 classes, imbalanced) -> Deepest network
        self.age_expert = TaskExpert(
            input_dim=embed_dim,
            hidden_dim=512,
            output_dim=num_age_classes,
            num_layers=3,  # 3 residual layers for complexity
            dropout=dropout,
        )

        # Race: MEDIUM (7 classes) -> Medium network
        self.race_expert = TaskExpert(
            input_dim=embed_dim,
            hidden_dim=384,
            output_dim=num_race_classes,
            num_layers=2,  # 2 residual layers
            dropout=dropout,
        )

        # Gender: EASIEST (2 classes, balanced) -> Lightest network
        self.gender_expert = TaskExpert(
            input_dim=embed_dim,
            hidden_dim=256,
            output_dim=num_gender_classes,
            num_layers=1,  # 1 residual layer
            dropout=dropout * 0.5,  # Less dropout for easier task
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights following IResNet style"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, return_embedding=False):
        # ===== Backbone feature extraction =====
        embedding = self.backbone(x)  # [B, 512]

        # ===== Shared processing with enhancement =====
        shared_feat = self.shared_fc(embedding)  # [B, 512]

        # ===== Cross-task attention =====
        if self.use_cross_attention:
            # Prepare task-specific features (all start from shared_feat)
            age_feat = shared_feat
            gender_feat = shared_feat
            race_feat = shared_feat

            # Stack: [3, B, 512]
            task_features = torch.stack([age_feat, gender_feat, race_feat], dim=0)

            # Apply cross-task attention
            attended_features = self.cross_attention(task_features)

            # Residual connection + normalization
            task_features = self.task_norm(task_features + attended_features)

            # Unstack
            age_feat, gender_feat, race_feat = (
                task_features[0],
                task_features[1],
                task_features[2],
            )
        else:
            age_feat = gender_feat = race_feat = shared_feat

        # ===== Task-specific predictions =====
        age_logits = self.age_expert(age_feat)
        gender_logits = self.gender_expert(gender_feat)
        race_logits = self.race_expert(race_feat)

        output = {
            "age": age_logits,
            "gender": gender_logits,
            "race": race_logits,
        }

        if return_embedding:
            output["embedding"] = embedding
            output["shared_feat"] = shared_feat

        return output

    def parameter_groups(
        self,
        lr_backbone: float = 1e-4,
        lr_heads: float = 3e-4,
        weight_decay: float = 1e-2,
    ):
        """Separate parameter groups for backbone and heads"""
        # 1) Backbone parameters
        backbone_decay, backbone_no_decay = [], []

        for name, param in self.backbone.named_parameters():
            if not param.requires_grad:
                continue

            # CRITICAL: Exclude ALL batch norm layers and bias from weight decay
            # IResNet has: bn1, bn2, bn3 (in blocks), and features (final BN1d)
            is_bn_or_bias = (
                "bn1" in name
                or "bn2" in name
                or "bn3" in name  # Conv BNs
                or "features" in name  # Final BN1d - MUST exclude!
                or "downsample.1" in name  # BN in residual downsample
                or name.endswith("bias")
                or param.ndim == 1
            )

            if is_bn_or_bias:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)

        # 2) Head parameters (shared_fc, cross_attention, experts)
        head_decay, head_no_decay = [], []

        for name, param in self.named_parameters():
            if name.startswith("backbone.") or not param.requires_grad:
                continue

            # Exclude BN, LN, bias from weight decay
            is_norm_or_bias = (
                param.ndim == 1
                or name.endswith("bias")
                or "norm" in name.lower()
                or ".bn" in name  # BatchNorm in heads
            )

            if is_norm_or_bias:
                head_no_decay.append(param)
            else:
                head_decay.append(param)

        print(
            f"[parameter_groups] Backbone: {len(backbone_decay)} decay, {len(backbone_no_decay)} no-decay"
        )
        print(
            f"[parameter_groups] Heads: {len(head_decay)} decay, {len(head_no_decay)} no-decay"
        )

        return [
            {"params": backbone_decay, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": backbone_no_decay, "lr": lr_backbone, "weight_decay": 0.0},
            {"params": head_decay, "lr": lr_heads, "weight_decay": weight_decay},
            {"params": head_no_decay, "lr": lr_heads, "weight_decay": 0.0},
        ]

    def freeze_backbone(self):
        """
        Freeze ALL backbone parameters and set ALL BatchNorm layers to eval mode.

        CRITICAL for Phase 1: Only train classification heads.
        """
        # Freeze all parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Set ALL BN layers to eval mode (including bn1, bn2, features)
        for module in self.backbone.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                module.eval()
                # Disable gradient tracking for BN parameters
                for param in module.parameters():
                    param.requires_grad = False

        print(
            "[freeze_backbone] All backbone params frozen, all BN layers in eval mode"
        )

    def unfreeze_backbone(self):
        for name, param in self.backbone.named_parameters():
            # Check if parameter is part of BatchNorm
            is_bn_param = (
                "bn1" in name
                or "bn2" in name
                or "bn3" in name  # Conv BNs
                or "features" in name  # Final BN1d
                or "downsample.1" in name  # BN in residual connections
            )

            if is_bn_param:
                param.requires_grad = False  # Keep BN frozen
            else:
                param.requires_grad = True  # Unfreeze conv/fc

        # Keep all BN modules in eval mode
        for module in self.backbone.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                module.eval()

        print(
            "[unfreeze_backbone] Conv/FC unfrozen, ALL BN layers kept frozen in eval mode"
        )

    def unfreeze_last_layers(self, k=1):
        # Freeze all first
        self.freeze_backbone()

        layers = [
            self.backbone.layer4,
            self.backbone.layer3,
            self.backbone.layer2,
            self.backbone.layer1,
        ]

        for i in range(min(k, len(layers))):
            for name, param in layers[i].named_parameters():
                is_bn_param = "bn" in name or "downsample.1" in name
                if not is_bn_param:
                    param.requires_grad = True

        # Always unfreeze final fc layer
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

        # Ensure features (final BN1d) stays frozen
        for param in self.backbone.features.parameters():
            param.requires_grad = False

        # Keep ALL BN in eval mode
        for module in self.backbone.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                module.eval()

        print(
            f"[unfreeze_last_layers] Last {k} layer(s) + fc unfrozen, ALL BN kept frozen in eval"
        )

    def train(self, mode: bool = True):
        super().train(mode)

        if mode:
            for m in self.backbone.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    m.eval()
        return self
