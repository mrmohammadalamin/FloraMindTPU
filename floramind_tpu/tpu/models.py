"""
Pure-PyTorch TPU-Optimized Neural Architectures for FloraMind TPU.

Zero dependency on `torchvision`. All models enforce static tensor shapes
(`(B, 3, 224, 224)` for vision, `(B, 8, 12)` for longitudinal sequences) to
guarantee zero XLA dynamic-shape recompilations on Google Cloud TPU (`v5e` / `v6e Trillium`).

Models:
1. `FloraMindUniversalVisionNet` (Multi-Task Cloud TPU Teacher: Conv-Stem + ViT Hybrid)
2. `FloraMindLiteRTStudentNet` (Edge Mobile Student: Depthwise-Separable Inverted Residual)
3. `FloraMindTemporalForecaster` (Longitudinal Health & Lesion Progression Transformer)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from floramind_tpu.config import (
    DISEASE_STRESS_CLASSES,
    FORECAST_HORIZONS_DAYS,
    FORECAST_SCENARIOS,
    SPECIES_CATALOG,
    STATIC_IMAGE_SIZE,
    STATIC_SEQ_LEN,
    UNIVERSAL_SYMPTOM_PRIMITIVES,
)


class _ViTSelfAttentionBlock(nn.Module):
    """
    Pure-PyTorch Vision Transformer Encoder Block that explicitly exposes
    spatial self-attention weights from the `[CLS]` token to the `14x14` patch grid
    for Teacher-to-Student Knowledge Distillation.
    """

    def __init__(self, dim: int, num_heads: int = 6, mlp_ratio: float = 3.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: `(B, N, D)` where `N = 1 + 196 = 197`.
        Returns:
            out: `(B, N, D)`
            attn_probs: `(B, num_heads, N, N)`
        """
        b, n, c = x.shape
        normed = self.norm1(x)
        qkv = self.qkv(normed).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, H, N, head_dim)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)

        context = torch.matmul(attn_probs, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.drop(self.proj(context))
        x = x + self.mlp(self.norm2(x))
        return x, attn_probs


class FloraMindUniversalVisionNet(nn.Module):
    """
    Cloud TPU Multi-Task Vision Teacher Model (`Conv-Stem + ViT-Hybrid`).

    Accepts static `(B, 3, 224, 224)` RGB leaf/canopy tensors and predicts:
      - `species_logits`: `(B, num_species)` (Anchor species + Continual Fine-Tuning extension)
      - `disease_logits`: `(B, num_diseases)` (18 biotic/abiotic stress classes)
      - `primitive_logits`: `(B, 9)` (9 Universal Phytopathological Symptom Primitives)
      - `lesion_mask`: `(B, 1, 56, 56)` spatial lesion segmentation probability map
      - `embedding`: `(B, embed_dim)` L2-normalized semantic representation for RAG & Temporal Model
      - `attention_map`: `(B, 14, 14)` spatial attention map for Teacher -> Student transfer
    """

    def __init__(
        self,
        num_species: int = len(SPECIES_CATALOG),
        num_diseases: int = len(DISEASE_STRESS_CLASSES),
        num_primitives: int = len(UNIVERSAL_SYMPTOM_PRIMITIVES),
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 6,
    ) -> None:
        super().__init__()
        self.num_species = num_species
        self.num_diseases = num_diseases
        self.num_primitives = num_primitives
        self.embed_dim = embed_dim
        self.grid_size = 14
        self.num_patches = self.grid_size * self.grid_size  # 196

        # High-resolution stem producing (B, 48, 56, 56) for lesion boundary preservation
        self.stem_56 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )

        # Patch projection from (B, 48, 56, 56) -> (B, embed_dim, 14, 14)
        self.patch_proj = nn.Conv2d(48, embed_dim, kernel_size=4, stride=4, padding=0)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.num_patches, embed_dim))

        self.blocks = nn.ModuleList(
            [_ViTSelfAttentionBlock(dim=embed_dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # Multi-task classification & embedding heads
        self.spectral_proj = nn.Sequential(
            nn.Linear(12, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.species_head = nn.Linear(embed_dim, num_species)
        self.disease_head = nn.Linear(embed_dim, num_diseases)
        self.primitive_head = nn.Linear(embed_dim, num_primitives)
        self.embedding_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Spatial Lesion Segmentation Decoder -> (B, 1, 56, 56)
        self.lesion_decoder = nn.Sequential(
            nn.Conv2d(embed_dim + 48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.lesion_prior_weight = nn.Parameter(torch.tensor(0.65))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def expand_species_head(self, new_num_species: int) -> None:
        """
        Dynamically expands the species classification head for On-Demand Continual
        Crop/Species Fine-Tuning while preserving all previously learned weights.
        """
        if new_num_species <= self.num_species:
            return
        old_head = self.species_head
        device = old_head.weight.device
        dtype = old_head.weight.dtype
        new_head = nn.Linear(self.embed_dim, new_num_species, device=device, dtype=dtype)
        with torch.no_grad():
            nn.init.trunc_normal_(new_head.weight, std=0.02)
            nn.init.zeros_(new_head.bias)
            new_head.weight[: self.num_species].copy_(old_head.weight)
            new_head.bias[: self.num_species].copy_(old_head.bias)
        self.species_head = new_head
        self.num_species = new_num_species

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass enforcing static `(B, 3, 224, 224)` resolution.
        """
        if x.shape[-2:] != (STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE):
            x = F.interpolate(
                x,
                size=(STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )

        b = x.shape[0]
        feat_56 = self.stem_56(x)  # (B, 48, 56, 56)
        patch_grid = self.patch_proj(feat_56)  # (B, D, 14, 14)

        tokens = patch_grid.flatten(2).transpose(1, 2)  # (B, 196, D)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1) + self.pos_embed

        last_attn = None
        for blk in self.blocks:
            tokens, last_attn = blk(tokens)

        tokens = self.norm(tokens)
        cls_out = tokens[:, 0]  # (B, D)
        patch_tokens = tokens[:, 1:]  # (B, 196, D)

        # Extract spatial attention map from [CLS] token over 14x14 patches
        if last_attn is not None:
            cls_to_patches = last_attn[:, :, 0, 1:].mean(dim=1)  # (B, 196)
            attention_map = cls_to_patches.reshape(b, self.grid_size, self.grid_size)
        else:
            attention_map = patch_tokens.norm(dim=-1).reshape(b, self.grid_size, self.grid_size)

        # Normalize spatial attention map for stable L2 distillation
        attention_map = attention_map / (attention_map.sum(dim=(-2, -1), keepdim=True) + 1e-6)

        # Spatial Lesion Decoder + Spectral Chlorosis/Necrosis Prior at 56x56
        spatial_14 = patch_tokens.transpose(1, 2).reshape(b, self.embed_dim, self.grid_size, self.grid_size)
        spatial_56 = F.interpolate(spatial_14, size=(56, 56), mode="bilinear", align_corners=False)
        lesion_logits = self.lesion_decoder(torch.cat([spatial_56, feat_56], dim=1))

        rgb_56 = F.avg_pool2d(x, kernel_size=4, stride=4)  # (B, 3, 56, 56)
        r56, g56, b56 = rgb_56[:, 0:1], rgb_56[:, 1:2], rgb_56[:, 2:3]
        # Leaf foreground indicator (non-dark background)
        fg_mask = torch.sigmoid(((r56 + g56 + b56) - 0.52) * 14.0)
        exg_56 = (2.0 * g56 - r56 - b56) / (r56 + g56 + b56 + 1e-4)
        spectral_lesion_prior = torch.clamp((0.20 - exg_56) * 4.5, 0.0, 1.0) * fg_mask
        w_prior = torch.sigmoid(self.lesion_prior_weight)
        lesion_mask = w_prior * spectral_lesion_prior + (1.0 - w_prior) * torch.sigmoid(lesion_logits)
        lesion_mask = lesion_mask.clamp(1e-4, 1.0 - 1e-4)

        # Fuse global RGB/ExG/VARI & lesion statistics with ViT [CLS] token
        mean_rgb = rgb_56.mean(dim=(2, 3))  # (B, 3)
        std_rgb = rgb_56.std(dim=(2, 3))  # (B, 3)
        center_rgb = rgb_56[:, :, 14:42, 14:42].mean(dim=(2, 3))  # (B, 3)
        lesion_stats = torch.cat(
            [
                spectral_lesion_prior.mean(dim=(2, 3)),
                spectral_lesion_prior.amax(dim=(2, 3)),
                exg_56.mean(dim=(2, 3)),
            ],
            dim=1,
        )  # (B, 3)
        spec_vec = torch.cat([mean_rgb, std_rgb, center_rgb, lesion_stats], dim=1)  # (B, 12)
        fused_cls = cls_out + self.spectral_proj(spec_vec)

        species_logits = self.species_head(fused_cls)
        disease_logits = self.disease_head(fused_cls)
        primitive_logits = self.primitive_head(fused_cls)
        embedding = F.normalize(self.embedding_proj(fused_cls), p=2, dim=-1)

        return {
            "species_logits": species_logits,
            "disease_logits": disease_logits,
            "primitive_logits": primitive_logits,
            "lesion_mask": lesion_mask,
            "embedding": embedding,
            "attention_map": attention_map,
        }


# Alias for backward reference compatibility
FloraMindMultiTaskVisionNet = FloraMindUniversalVisionNet


class _InvertedResidualBlock(nn.Module):
    """
    LiteRT-friendly MobileNetV3-style Depthwise-Separable Inverted Residual Block.
    Uses only standard `Conv2d`, `BatchNorm2d`, `Hardswish`, and `ReLU`.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand_ratio: int = 3) -> None:
        super().__init__()
        self.use_res_connect = stride == 1 and in_ch == out_ch
        hidden_dim = in_ch * expand_ratio

        layers: List[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.Hardswish(inplace=False),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.Hardswish(inplace=False),
                nn.Conv2d(hidden_dim, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class FloraMindLiteRTStudentNet(nn.Module):
    """
    Compact MobileNetV3-Style Student Network for On-Device LiteRT Edge Deployment.

    Trained via TPU Teacher-Student Knowledge Distillation from `FloraMindUniversalVisionNet`.
    Uses exclusively LiteRT-supported operators (`Conv2d`, `BatchNorm2d`, `Hardswish`,
    `ReLU`, `AdaptiveAvgPool2d`, `Linear`).
    """

    def __init__(
        self,
        num_species: int = len(SPECIES_CATALOG),
        num_diseases: int = len(DISEASE_STRESS_CLASSES),
        num_primitives: int = len(UNIVERSAL_SYMPTOM_PRIMITIVES),
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        self.num_species = num_species
        self.num_diseases = num_diseases
        self.num_primitives = num_primitives
        self.embed_dim = embed_dim

        # 224 -> 112 -> 56
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.Hardswish(inplace=False),
            _InvertedResidualBlock(24, 32, stride=2, expand_ratio=2),  # (B, 32, 56, 56)
        )

        # 56 -> 28 -> 14
        self.stage_28 = nn.Sequential(
            _InvertedResidualBlock(32, 48, stride=2, expand_ratio=3),
            _InvertedResidualBlock(48, 48, stride=1, expand_ratio=3),
        )
        self.stage_14 = nn.Sequential(
            _InvertedResidualBlock(48, 96, stride=2, expand_ratio=3),
            _InvertedResidualBlock(96, 128, stride=1, expand_ratio=3),
        )

        self.head_conv = nn.Sequential(
            nn.Conv2d(128, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.Hardswish(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.species_head = nn.Linear(embed_dim, num_species)
        self.disease_head = nn.Linear(embed_dim, num_diseases)
        self.primitive_head = nn.Linear(embed_dim, num_primitives)
        self.embedding_proj = nn.Linear(embed_dim, embed_dim)

        # Lightweight lesion mask head from 56x56 + upsampled 14x14 features
        self.lesion_From_14 = nn.Conv2d(embed_dim, 32, kernel_size=1)
        self.lesion_head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def expand_species_head(self, new_num_species: int) -> None:
        """Expands the student species classifier head for custom species registration."""
        if new_num_species <= self.num_species:
            return
        old_head = self.species_head
        device = old_head.weight.device
        dtype = old_head.weight.dtype
        new_head = nn.Linear(self.embed_dim, new_num_species, device=device, dtype=dtype)
        with torch.no_grad():
            nn.init.trunc_normal_(new_head.weight, std=0.02)
            nn.init.zeros_(new_head.bias)
            new_head.weight[: self.num_species].copy_(old_head.weight)
            new_head.bias[: self.num_species].copy_(old_head.bias)
        self.species_head = new_head
        self.num_species = new_num_species

    def _compute_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat_56 = self.stem(x)  # (B, 32, 56, 56)
        feat_28 = self.stage_28(feat_56)  # (B, 48, 28, 28)
        feat_14 = self.head_conv(self.stage_14(feat_28))  # (B, embed_dim, 14, 14)

        # Spatial attention proxy from 14x14 feature energy
        energy_14 = feat_14.pow(2).mean(dim=1)  # (B, 14, 14)
        attention_map = energy_14 / (energy_14.sum(dim=(-2, -1), keepdim=True) + 1e-6)

        pooled = self.pool(feat_14).flatten(1)  # (B, embed_dim)
        species_logits = self.species_head(pooled)
        disease_logits = self.disease_head(pooled)
        primitive_logits = self.primitive_head(pooled)
        embedding = F.normalize(self.embedding_proj(pooled), p=2, dim=-1)

        up_14 = F.interpolate(self.lesion_From_14(feat_14), size=(56, 56), mode="bilinear", align_corners=False)
        learned_mask = torch.sigmoid(self.lesion_head(feat_56 + up_14))  # (B, 1, 56, 56)

        rgb_56 = F.avg_pool2d(x, kernel_size=4, stride=4)
        r56, g56, b56 = rgb_56[:, 0:1], rgb_56[:, 1:2], rgb_56[:, 2:3]
        fg_mask = torch.sigmoid(((r56 + g56 + b56) - 0.52) * 14.0)
        exg_56 = (2.0 * g56 - r56 - b56) / (r56 + g56 + b56 + 1e-4)
        spectral_prior = torch.clamp((0.20 - exg_56) * 4.5, 0.0, 1.0) * fg_mask
        lesion_mask = (0.60 * spectral_prior + 0.40 * learned_mask).clamp(1e-4, 1.0 - 1e-4)

        return species_logits, disease_logits, primitive_logits, lesion_mask, embedding, attention_map

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.shape[-2:] != (STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE):
            x = F.interpolate(
                x,
                size=(STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )
        (
            species_logits,
            disease_logits,
            primitive_logits,
            lesion_mask,
            embedding,
            attention_map,
        ) = self._compute_features(x)
        return {
            "species_logits": species_logits,
            "disease_logits": disease_logits,
            "primitive_logits": primitive_logits,
            "lesion_mask": lesion_mask,
            "embedding": embedding,
            "attention_map": attention_map,
        }

    def forward_litert_tuple(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Flat tuple output `(species_logits, disease_logits, primitive_logits, lesion_mask)`
        for clean `ai_edge_torch` / `torch.jit.trace` mobile graph export.
        """
        species_logits, disease_logits, primitive_logits, lesion_mask, _, _ = self._compute_features(x)
        return species_logits, disease_logits, primitive_logits, lesion_mask


class LiteRTExportWrapper(nn.Module):
    """Wraps `FloraMindLiteRTStudentNet.forward_litert_tuple` for TorchScript / LiteRT export."""

    def __init__(self, student: FloraMindLiteRTStudentNet) -> None:
        super().__init__()
        self.student = student

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.student.forward_litert_tuple(x)


class FloraMindTemporalForecaster(nn.Module):
    """
    Longitudinal Plant Health & Lesion Progression Transformer.

    Consumes static sequence tensors `seq_features` of shape `(B, 8, 12)`
    (representing up to 8 historical observations padded to fixed length 8):
      Features per step:
        [0]: health_index / 100.0
        [1]: alap_pct / 100.0
        [2]: exg_index
        [3]: vari_index
        [4]: temp_c / 45.0
        [5]: rh_pct / 100.0
        [6]: soil_moisture_pct / 100.0
        [7]: vpd_kpa / 3.5
        [8]: intervention_code / 2.0
        [9]: delta_days / 30.0
        [10]: fungal_bacterial_risk
        [11]: abiotic_pest_risk

    Plus `scenario_id` (`0=untreated`, `1=recommended_remediation`, `2=optimal_cultivation`)
    and `env_context` `(B, 4)` (`[temp_c, rh_pct, soil_moisture_pct, vpd_kpa]`).

    Outputs trajectories across the 5 forecast horizons `[Day 1, Day 3, Day 7, Day 14, Day 30]`:
      - `health_trajectory`: `(B, 5)` in `[0, 100]`
      - `alap_trajectory`: `(B, 5)` in `[0, 100]`
      - `uncertainty_bounds`: `(B, 5)` in `[1.0, 20.0]`
    """

    def __init__(
        self,
        input_dim: int = 12,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        num_horizons: int = len(FORECAST_HORIZONS_DAYS),
        num_scenarios: int = len(FORECAST_SCENARIOS),
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_horizons = num_horizons
        self.num_scenarios = num_scenarios

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, STATIC_SEQ_LEN, d_model))
        self.scenario_embed = nn.Embedding(num_scenarios, d_model)
        self.env_proj = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)

        self.health_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_horizons),
        )
        self.alap_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_horizons),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_horizons),
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        seq_features: torch.Tensor,
        scenario_id: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        env_context: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with static sequence shape `(B, 8, 12)`.
        """
        b, seq_len, feat_dim = seq_features.shape
        device = seq_features.device
        dtype = seq_features.dtype

        if seq_len < STATIC_SEQ_LEN:
            pad = torch.zeros((b, STATIC_SEQ_LEN - seq_len, feat_dim), device=device, dtype=dtype)
            seq_features = torch.cat([seq_features, pad], dim=1)
        elif seq_len > STATIC_SEQ_LEN:
            seq_features = seq_features[:, -STATIC_SEQ_LEN:, :]

        if scenario_id is None:
            scenario_id = torch.ones(b, dtype=torch.long, device=device)
        elif isinstance(scenario_id, int):
            scenario_id = torch.full((b,), scenario_id, dtype=torch.long, device=device)
        else:
            scenario_id = scenario_id.to(device=device, dtype=torch.long).view(b)

        if env_context is None:
            # Extract normalized temp, rh, soil_moisture, vpd from last sequence step
            env_context = seq_features[:, -1, 4:8]
        else:
            env_context = env_context.to(device=device, dtype=dtype)

        x = self.input_proj(seq_features) + self.pos_embed

        # Guard against all-True padding mask which would cause NaN in softmax
        safe_mask: Optional[torch.Tensor] = None
        if padding_mask is not None:
            safe_mask = padding_mask.to(device=device, dtype=torch.bool)
            if safe_mask.shape[1] != STATIC_SEQ_LEN:
                safe_mask = None
            else:
                all_masked = safe_mask.all(dim=1)
                if all_masked.any():
                    safe_mask = safe_mask.clone()
                    safe_mask[all_masked, 0] = False

        encoded = self.norm(self.encoder(x, src_key_padding_mask=safe_mask))

        # Pool valid steps + last observation representation
        last_step = encoded[:, -1, :]
        mean_step = encoded.mean(dim=1)
        seq_repr = 0.6 * last_step + 0.4 * mean_step

        cond_repr = self.scenario_embed(scenario_id.clamp(0, self.num_scenarios - 1)) + self.env_proj(env_context)
        fused = torch.cat([seq_repr, cond_repr], dim=-1)

        health_trajectory = torch.sigmoid(self.health_head(fused)) * 100.0
        alap_trajectory = torch.sigmoid(self.alap_head(fused)) * 100.0
        uncertainty_bounds = 1.5 + torch.sigmoid(self.uncertainty_head(fused)) * 12.0

        return {
            "health_trajectory": health_trajectory,
            "alap_trajectory": alap_trajectory,
            "uncertainty_bounds": uncertainty_bounds,
        }

    def forecast_all_scenarios(
        self,
        current_health: float,
        current_alap: float,
        disease_type: str = "fungal",
        temp_c: float = 24.0,
        rh_pct: float = 65.0,
        soil_moisture_pct: float = 55.0,
        vpd_kpa: float = 1.05,
        custom_intervention_efficacy: Optional[float] = None,
        historical_sequence: Optional[List[Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """Convenience method delegating to the hybrid neural-epidemiological forecaster."""
        return forecast_all_scenarios(
            current_health=current_health,
            current_alap=current_alap,
            disease_type=disease_type,
            temp_c=temp_c,
            rh_pct=rh_pct,
            soil_moisture_pct=soil_moisture_pct,
            vpd_kpa=vpd_kpa,
            custom_intervention_efficacy=custom_intervention_efficacy,
            model=self,
            historical_sequence=historical_sequence,
        )


def _compute_microclimate_stress_multiplier(
    disease_type: str,
    temp_c: float,
    rh_pct: float,
    soil_moisture_pct: float,
    vpd_kpa: float,
) -> float:
    """
    Computes phytopathological microclimate stress multiplier in `[0.55, 1.85]`.
    - Fungal/oomycete/bacterial pathogens accelerate rapidly under high relative humidity (>75%)
      and warm leaf wetness temperatures (18-29C).
    - Abiotic drought/sunscald & spider mites accelerate under high VPD (>1.6 kPa), high temperature (>30C),
      and low soil moisture (<35%).
    - Root/crown rot accelerates under waterlogged soil (>80% moisture).
    """
    dtype = (disease_type or "fungal").lower()
    stress = 1.0

    if dtype in ("fungal", "oomycete", "bacterial"):
        if rh_pct > 75.0:
            stress += (rh_pct - 75.0) * 0.022
        elif rh_pct < 55.0:
            stress -= (55.0 - rh_pct) * 0.008
        if 18.0 <= temp_c <= 29.0:
            stress += 0.12
        elif temp_c > 34.0 or temp_c < 10.0:
            stress -= 0.10
    elif dtype in ("abiotic_stress", "pest_damage"):
        if temp_c > 28.0:
            stress += (temp_c - 28.0) * 0.035
        if soil_moisture_pct < 40.0:
            stress += (40.0 - soil_moisture_pct) * 0.018
        if vpd_kpa > 1.5:
            stress += (vpd_kpa - 1.5) * 0.22
    elif "root" in dtype:
        if soil_moisture_pct > 72.0:
            stress += (soil_moisture_pct - 72.0) * 0.028
    elif dtype == "healthy":
        if 18.0 <= temp_c <= 27.0 and 45.0 <= rh_pct <= 70.0 and 45.0 <= soil_moisture_pct <= 68.0:
            stress = 0.70
        else:
            stress = 1.05

    return float(max(0.55, min(1.85, stress)))


def build_static_sequence_tensor(
    current_health: float,
    current_alap: float,
    disease_type: str = "fungal",
    temp_c: float = 24.0,
    rh_pct: float = 65.0,
    soil_moisture_pct: float = 55.0,
    vpd_kpa: float = 1.05,
    historical_sequence: Optional[List[Dict[str, float]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constructs a static `(1, 8, 12)` tensor and `(1, 8)` boolean padding mask
    from historical observations or the current plant state.
    """
    seq = torch.zeros((1, STATIC_SEQ_LEN, 12), dtype=torch.float32)
    mask = torch.ones((1, STATIC_SEQ_LEN), dtype=torch.bool)

    is_biotic = 1.0 if (disease_type or "").lower() in ("fungal", "oomycete", "bacterial", "viral") else 0.0
    is_abiotic_pest = 1.0 - is_biotic if (disease_type or "").lower() != "healthy" else 0.0

    records: List[Dict[str, float]] = list(historical_sequence or [])
    if not records:
        records = [
            {
                "health_index": current_health,
                "alap_pct": current_alap,
                "exg": max(0.05, 0.42 - current_alap * 0.004),
                "vari": max(0.02, 0.28 - current_alap * 0.003),
                "temp_c": temp_c,
                "rh_pct": rh_pct,
                "soil_moisture_pct": soil_moisture_pct,
                "vpd_kpa": vpd_kpa,
                "intervention_code": 0.0,
                "delta_days": 0.0,
            }
        ]

    records = records[-STATIC_SEQ_LEN:]
    start_idx = STATIC_SEQ_LEN - len(records)
    for i, rec in enumerate(records):
        pos = start_idx + i
        mask[0, pos] = False
        h = float(rec.get("health_index", current_health))
        a = float(rec.get("alap_pct", current_alap))
        exg = float(rec.get("exg", max(0.05, 0.42 - a * 0.004)))
        vari = float(rec.get("vari", max(0.02, 0.28 - a * 0.003)))
        seq[0, pos, 0] = h / 100.0
        seq[0, pos, 1] = a / 100.0
        seq[0, pos, 2] = exg
        seq[0, pos, 3] = vari
        seq[0, pos, 4] = float(rec.get("temp_c", temp_c)) / 45.0
        seq[0, pos, 5] = float(rec.get("rh_pct", rh_pct)) / 100.0
        seq[0, pos, 6] = float(rec.get("soil_moisture_pct", soil_moisture_pct)) / 100.0
        seq[0, pos, 7] = float(rec.get("vpd_kpa", vpd_kpa)) / 3.5
        seq[0, pos, 8] = float(rec.get("intervention_code", 0.0)) / 2.0
        seq[0, pos, 9] = float(rec.get("delta_days", float(i * 3))) / 30.0
        seq[0, pos, 10] = is_biotic
        seq[0, pos, 11] = is_abiotic_pest

    return seq, mask


def forecast_all_scenarios(
    current_health: float,
    current_alap: float,
    disease_type: str = "fungal",
    temp_c: float = 24.0,
    rh_pct: float = 65.0,
    soil_moisture_pct: float = 55.0,
    vpd_kpa: float = 1.05,
    custom_intervention_efficacy: Optional[float] = None,
    model: Optional[FloraMindTemporalForecaster] = None,
    historical_sequence: Optional[List[Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Runs the `FloraMindTemporalForecaster` across all 3 counterfactual scenarios
    (`untreated`, `recommended_remediation`, `optimal_cultivation`) and blends
    neural predictions with epidemiological logistic progression/recovery kinetics.

    Guarantees `is_simulated_forecast: True` per FloraMind TPU Epistemic Safety Rule 3.
    """
    h0 = float(max(5.0, min(99.0, current_health)))
    a0 = float(max(0.2, min(95.0, current_alap)))
    stress_mult = _compute_microclimate_stress_multiplier(
        disease_type=disease_type,
        temp_c=temp_c,
        rh_pct=rh_pct,
        soil_moisture_pct=soil_moisture_pct,
        vpd_kpa=vpd_kpa,
    )

    seq, mask = build_static_sequence_tensor(
        current_health=h0,
        current_alap=a0,
        disease_type=disease_type,
        temp_c=temp_c,
        rh_pct=rh_pct,
        soil_moisture_pct=soil_moisture_pct,
        vpd_kpa=vpd_kpa,
        historical_sequence=historical_sequence,
    )
    env_tensor = torch.tensor(
        [[temp_c / 45.0, rh_pct / 100.0, soil_moisture_pct / 100.0, vpd_kpa / 3.5]],
        dtype=torch.float32,
    )

    neural_outputs: Dict[int, Dict[str, List[float]]] = {}
    if model is not None:
        was_training = model.training
        model.eval()
        try:
            dev = next(model.parameters()).device
            seq_d = seq.to(dev)
            mask_d = mask.to(dev)
            env_d = env_tensor.to(dev)
            with torch.no_grad():
                for sc_id in (0, 1, 2):
                    sc_t = torch.tensor([sc_id], dtype=torch.long, device=dev)
                    out = model(seq_d, scenario_id=sc_t, padding_mask=mask_d, env_context=env_d)
                    neural_outputs[sc_id] = {
                        "health": out["health_trajectory"][0].detach().cpu().tolist(),
                        "alap": out["alap_trajectory"][0].detach().cpu().tolist(),
                        "uncertainty": out["uncertainty_bounds"][0].detach().cpu().tolist(),
                    }
        finally:
            if was_training:
                model.train()

    is_healthy = (disease_type or "").lower() == "healthy" and a0 < 3.0
    horizons = list(FORECAST_HORIZONS_DAYS)  # [1, 3, 7, 14, 30]
    horizon_labels = [f"Day {d}" for d in horizons]

    scenario_meta = {
        0: {
            "key": "untreated",
            "label": "Untreated Baseline (No Intervention)",
            "efficacy": 0.0 if custom_intervention_efficacy is None else max(0.0, custom_intervention_efficacy * 0.15),
        },
        1: {
            "key": "recommended_remediation",
            "label": "Recommended IPM Remediation Protocol",
            "efficacy": 0.68 if custom_intervention_efficacy is None else float(custom_intervention_efficacy),
        },
        2: {
            "key": "optimal_cultivation",
            "label": "Optimal IPM + Microclimate & Nutrient Optimization",
            "efficacy": 0.90
            if custom_intervention_efficacy is None
            else min(0.98, float(custom_intervention_efficacy) * 1.22),
        },
    }

    scenarios_result: Dict[str, Any] = {}
    for sc_id, meta in scenario_meta.items():
        eff = float(meta["efficacy"])
        health_curve: List[float] = []
        alap_curve: List[float] = []
        unc_curve: List[float] = []
        exg_curve: List[float] = []
        timeline_points: List[Dict[str, Any]] = []

        for idx, day in enumerate(horizons):
            t_norm = day / 30.0
            if is_healthy:
                if sc_id == 0:
                    det_alap = min(35.0, a0 + (stress_mult - 0.75) * 8.5 * t_norm)
                    det_health = max(55.0, h0 - (stress_mult - 0.75) * 12.0 * t_norm)
                elif sc_id == 1:
                    det_alap = max(0.3, a0 * (1.0 - 0.35 * t_norm))
                    det_health = min(98.5, h0 + (96.0 - h0) * (1.0 - math.exp(-day / 14.0)))
                else:
                    det_alap = max(0.2, a0 * (1.0 - 0.55 * t_norm))
                    det_health = min(99.2, h0 + (98.5 - h0) * (1.0 - math.exp(-day / 10.0)))
            else:
                if sc_id == 0:
                    # Logistic lesion expansion under untreated pathogen/stress pressure
                    growth_rate = 0.095 * stress_mult
                    carrying_cap = 88.0
                    det_alap = carrying_cap / (
                        1.0 + ((carrying_cap - a0) / max(0.5, a0)) * math.exp(-growth_rate * day)
                    )
                    det_health = max(8.0, h0 - (det_alap - a0) * 0.92 - 4.5 * stress_mult * t_norm)
                else:
                    # Initial lag (Day 1-3) followed by new healthy foliar flush & lesion arrest
                    effective_stress = max(0.55, stress_mult * (1.0 - 0.45 * eff))
                    arrest_factor = eff * (1.0 - math.exp(-day / (7.5 if sc_id == 1 else 5.0)))
                    residual_spread = max(0.0, (1.0 - eff * 1.15)) * 14.0 * effective_stress * t_norm
                    det_alap = max(0.8, a0 * (1.0 - 0.72 * arrest_factor) + residual_spread)
                    recovery_ceiling = 91.0 if sc_id == 1 else 96.5
                    recovery_gain = (recovery_ceiling - h0) * arrest_factor
                    det_health = max(12.0, min(98.5, h0 + recovery_gain - residual_spread * 0.6))

            det_unc = 2.0 + (day ** 0.55) * (1.15 if sc_id == 0 else 0.75)

            # Blend with neural forecaster output (25% neural refinement + 75% biophysical constraint)
            if sc_id in neural_outputs:
                nh = neural_outputs[sc_id]["health"][idx]
                na = neural_outputs[sc_id]["alap"][idx]
                nu = neural_outputs[sc_id]["uncertainty"][idx]
                # Keep monotonic biological realism anchored while incorporating neural trajectory features
                final_h = 0.82 * det_health + 0.18 * nh
                final_a = 0.82 * det_alap + 0.18 * na
                final_u = 0.70 * det_unc + 0.30 * nu
            else:
                final_h = det_health
                final_a = det_alap
                final_u = det_unc

            final_h = round(float(max(5.0, min(99.5, final_h))), 2)
            final_a = round(float(max(0.1, min(95.0, final_a))), 2)
            final_u = round(float(max(1.2, min(18.0, final_u))), 2)
            est_exg = round(float(max(0.04, min(0.58, 0.08 + (final_h / 100.0) * 0.42 - (final_a / 100.0) * 0.18))), 3)

            health_curve.append(final_h)
            alap_curve.append(final_a)
            unc_curve.append(final_u)
            exg_curve.append(est_exg)

            if final_h >= 82.0:
                stage_desc = "Vigorous photosynthetic canopy & active apical growth"
            elif final_h >= 65.0:
                stage_desc = "Stabilizing foliage; active lesion containment & new leaf flush"
            elif final_h >= 42.0:
                stage_desc = "Moderate chlorosis/necrosis stress; reduced stomatal conductance"
            else:
                stage_desc = "Severe defoliation & coalescence of necrotic lesions"

            timeline_points.append(
                {
                    "day": day,
                    "label": f"Day {day}",
                    "health_index": final_h,
                    "alap_pct": final_a,
                    "uncertainty": final_u,
                    "exg_estimate": est_exg,
                    "stage_description": stage_desc,
                }
            )

        day_30_h_delta = round(health_curve[-1] - h0, 2)
        day_30_a_delta = round(alap_curve[-1] - a0, 2)

        if sc_id == 0:
            prog_summary = (
                f"Without intervention under current microclimate (stress={stress_mult:.2f}x), "
                f"lesion ALAP is projected to reach {alap_curve[-1]:.1f}% by Day 30 "
                f"(health index {health_curve[-1]:.1f}/100)."
            )
        elif sc_id == 1:
            prog_summary = (
                f"Applying recommended IPM remediation arrests lesion expansion within 3-7 days, "
                f"reducing ALAP to {alap_curve[-1]:.1f}% and restoring canopy health to {health_curve[-1]:.1f}/100 by Day 30."
            )
        else:
            prog_summary = (
                f"Combining targeted IPM with optimal VPD ({vpd_kpa:.2f} kPa -> 0.95 kPa), sanitation, and balanced nutrition "
                f"accelerates new leaf emergence, reaching {health_curve[-1]:.1f}/100 health by Day 30."
            )

        scenarios_result[meta["key"]] = {
            "scenario_id": sc_id,
            "scenario_key": meta["key"],
            "label": meta["label"],
            "intervention_efficacy": round(eff, 2),
            "health_index": health_curve,
            "health_trajectory": health_curve,
            "alap_pct": alap_curve,
            "alap_trajectory": alap_curve,
            "uncertainty_band": unc_curve,
            "canopy_vigor_exg": exg_curve,
            "day_30_health_delta": day_30_h_delta,
            "day_30_alap_delta": day_30_a_delta,
            "prognosis_summary": prog_summary,
            "timeline_points": timeline_points,
        }

    return {
        "is_simulated_forecast": True,
        "epistemic_notice": (
            "AI-Simulated Counterfactual Forecast (FloraMindTemporalForecaster + Phytopathological Kinetics). "
            "Distinct from timestamped recorded observations."
        ),
        "horizons_days": horizons,
        "horizon_labels": horizon_labels,
        "environmental_stress_factor": round(stress_mult, 3),
        "initial_state": {
            "current_health": round(h0, 2),
            "current_alap": round(a0, 2),
            "disease_type": disease_type,
            "temp_c": round(float(temp_c), 1),
            "rh_pct": round(float(rh_pct), 1),
            "soil_moisture_pct": round(float(soil_moisture_pct), 1),
            "vpd_kpa": round(float(vpd_kpa), 2),
        },
        "scenarios": scenarios_result,
        "assumptions": [
            f"Ambient microclimate held near T={temp_c:.1f}°C, RH={rh_pct:.1f}%, Soil Moisture={soil_moisture_pct:.1f}%, VPD={vpd_kpa:.2f} kPa.",
            "ALAP reduction over 14-30 days reflects emergence of new healthy foliage and pruning of severely necrotic tissue.",
            "Static sequence window (T=8) evaluated with zero XLA dynamic shape recompilations.",
        ],
    }
