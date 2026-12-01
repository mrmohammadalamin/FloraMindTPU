"""
Procedural Botanical & Phytopathological Dataset Generator and Real Image Folder Loader
for FloraMind TPU.

Synthesizes realistic `224x224` plant leaf images with species-specific leaf lamina
morphology, venation, and phytopathological symptoms (bullseye concentric rings for
Early Blight, water-soaked blotches for Late Blight, angular bacterial spots,
powdery mildew mycelia, rust pustules, interveinal chlorosis, stippling, and healthy
foliage) paired with pixel-accurate `(1, 56, 56)` lesion segmentation masks,
9-dim Universal Symptom Primitive multi-labels, and longitudinal progression sequences.

Also supports loading real agricultural datasets (`PlantVillage`, `PlantDoc`, or
custom farmer image directories) with automatic static `(3, 224, 224)` normalization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from floramind_tpu.config import (
    DEMO_MEDIA_DIR,
    DISEASE_STRESS_CLASSES,
    FORECAST_HORIZONS_DAYS,
    SPECIES_CATALOG,
    STATIC_IMAGE_SIZE,
    STATIC_SEQ_LEN,
    UNIVERSAL_SYMPTOM_PRIMITIVES,
)


# Mapping from each of the 18 disease/stress class IDs to the 9 universal symptom primitives
DISEASE_TO_PRIMITIVES_MAP: Dict[str, List[str]] = {
    "healthy_vigorous": [],
    "tomato_early_blight": ["necrotic_concentric_rings", "uniform_lower_leaf_yellowing"],
    "tomato_late_blight": ["water_soaked_blight_lesions", "turgor_loss_abiotic_wilt"],
    "pepper_bacterial_spot": ["angular_bacterial_spots", "interveinal_chlorosis"],
    "tomato_septoria_spot": ["necrotic_concentric_rings", "angular_bacterial_spots"],
    "powdery_mildew": ["white_powdery_mycelia"],
    "downy_mildew": ["water_soaked_blight_lesions", "interveinal_chlorosis"],
    "cereal_blast_blight": ["necrotic_concentric_rings", "water_soaked_blight_lesions"],
    "foliar_rust": ["orange_brown_rust_pustules"],
    "rose_black_spot": ["necrotic_concentric_rings", "uniform_lower_leaf_yellowing"],
    "mosaic_leaf_curl_virus": ["interveinal_chlorosis", "turgor_loss_abiotic_wilt"],
    "root_crown_soft_rot": ["turgor_loss_abiotic_wilt", "uniform_lower_leaf_yellowing"],
    "nitrogen_deficiency": ["uniform_lower_leaf_yellowing"],
    "magnesium_iron_chlorosis": ["interveinal_chlorosis"],
    "calcium_blossom_end_rot": ["necrotic_concentric_rings", "turgor_loss_abiotic_wilt"],
    "spider_mites_thrips": ["stippling_webbing_pest_damage", "interveinal_chlorosis"],
    "aphids_whiteflies": ["stippling_webbing_pest_damage", "white_powdery_mycelia"],
    "drought_heat_sunscald": ["turgor_loss_abiotic_wilt", "necrotic_concentric_rings"],
}


def get_primitive_target_vector(disease_idx: int) -> torch.Tensor:
    """Returns a 9-element binary float32 tensor for `UNIVERSAL_SYMPTOM_PRIMITIVES`."""
    vec = torch.zeros(len(UNIVERSAL_SYMPTOM_PRIMITIVES), dtype=torch.float32)
    if 0 <= disease_idx < len(DISEASE_STRESS_CLASSES):
        disease_id = DISEASE_STRESS_CLASSES[disease_idx]["id"]
        active_prims = DISEASE_TO_PRIMITIVES_MAP.get(disease_id, [])
        for p in active_prims:
            if p in UNIVERSAL_SYMPTOM_PRIMITIVES:
                vec[UNIVERSAL_SYMPTOM_PRIMITIVES.index(p)] = 1.0
    return vec


def synthesize_plant_leaf_sample(
    species_idx: int = 0,
    disease_idx: int = 1,
    severity: float = 0.25,
    seed: Optional[int] = None,
    image_size: int = STATIC_IMAGE_SIZE,
) -> Dict[str, Any]:
    """
    Procedurally synthesizes a realistic `224x224` RGB leaf image (`rgb_uint8`),
    normalized PyTorch tensor `(3, 224, 224)`, ground-truth lesion mask `(1, 56, 56)`,
    and taxonomic/symptom labels.
    """
    rng = np.random.default_rng(seed)
    h = w = int(image_size)

    species_idx = int(species_idx) % len(SPECIES_CATALOG)
    disease_idx = int(disease_idx) % len(DISEASE_STRESS_CLASSES)
    species_info = SPECIES_CATALOG[species_idx]
    disease_info = DISEASE_STRESS_CLASSES[disease_idx]
    species_id = species_info["id"]
    disease_id = disease_info["id"]

    # 1. Natural soil/greenhouse background with soft vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = 38.0 + 12.0 * (yy / h)
    bg[:, :, 1] = 44.0 + 14.0 * (xx / w)
    bg[:, :, 2] = 32.0 + 10.0 * (yy / h)
    noise = rng.normal(0.0, 3.0, size=(h, w, 3)).astype(np.float32)
    img = np.clip(bg + noise, 0, 255).astype(np.uint8)

    # 2. Construct species-characteristic leaf lamina mask
    leaf_mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2 + int(rng.integers(-6, 7)), h // 2 + int(rng.integers(-6, 7))
    angle = float(rng.uniform(-12.0, 12.0))

    if species_id in ("oryza_sativa", "zea_mays", "triticum_aestivum"):
        # Elongated monocot cereal blade
        cv2.ellipse(leaf_mask, (cx, cy), (int(w * 0.16), int(h * 0.45)), angle, 0, 360, 255, -1)
    elif species_id == "aloe_vera":
        # Thick succulent lanceolate blade
        pts = np.array(
            [
                [cx, int(h * 0.07)],
                [cx - int(w * 0.22), int(h * 0.88)],
                [cx + int(w * 0.22), int(h * 0.88)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(leaf_mask, [pts], 255)
    elif species_id == "monstera_deliciosa":
        # Broad cordate tropical leaf with characteristic fenestrations
        cv2.ellipse(leaf_mask, (cx, cy), (int(w * 0.36), int(h * 0.40)), angle, 0, 360, 255, -1)
        for fy in (int(h * 0.36), int(h * 0.54), int(h * 0.68)):
            cv2.ellipse(leaf_mask, (cx - int(w * 0.18), fy), (18, 6), 15, 0, 360, 0, -1)
            cv2.ellipse(leaf_mask, (cx + int(w * 0.18), fy), (18, 6), -15, 0, 360, 0, -1)
    else:
        # Ovate/elliptical dicot leaf lamina
        rx = int(w * (0.31 + (species_idx % 4) * 0.02))
        ry = int(h * (0.39 + (species_idx % 3) * 0.02))
        cv2.ellipse(leaf_mask, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)

    leaf_bool = leaf_mask > 0

    # 3. Render base chlorophyll pigmentation & venation inside leaf lamina
    base_r = 44.0 + (species_idx % 5) * 4.0
    base_g = 138.0 + (species_idx % 6) * 6.0
    base_b = 42.0 + (species_idx % 4) * 4.0

    if disease_id in ("nitrogen_deficiency", "root_crown_soft_rot"):
        # Uniform pale chlorotic green-yellow
        base_r += 65.0 * severity * 2.0
        base_g += 28.0 * severity * 2.0
    elif disease_id == "magnesium_iron_chlorosis":
        # Interveinal yellowing gradient away from midrib
        dist_from_midrib = np.abs(xx - cx) / (w * 0.35)
        interveinal = np.clip(dist_from_midrib, 0.0, 1.0)
        base_r_map = base_r + 85.0 * interveinal * min(1.0, severity * 2.5)
        base_g_map = base_g + 35.0 * interveinal * min(1.0, severity * 2.5)
    else:
        base_r_map = np.full((h, w), base_r, dtype=np.float32)
        base_g_map = np.full((h, w), base_g, dtype=np.float32)

    if disease_id != "magnesium_iron_chlorosis":
        base_r_map = np.full((h, w), base_r, dtype=np.float32)
        base_g_map = np.full((h, w), base_g, dtype=np.float32)
    base_b_map = np.full((h, w), base_b, dtype=np.float32)

    # Subtle shading across leaf curvature
    radial = np.sqrt(((xx - cx) / (w * 0.4)) ** 2 + ((yy - cy) / (h * 0.4)) ** 2)
    shade = np.clip(1.08 - 0.18 * radial, 0.82, 1.08)

    leaf_rgb = np.stack(
        [
            base_r_map * shade,
            base_g_map * shade,
            base_b_map * shade,
        ],
        axis=-1,
    )
    leaf_rgb += rng.normal(0.0, 3.5, size=(h, w, 3))
    leaf_rgb = np.clip(leaf_rgb, 0, 255).astype(np.uint8)

    # Draw primary midrib and lateral veins
    vein_color = (int(min(255, base_r + 32)), int(min(255, base_g + 38)), int(min(255, base_b + 25)))
    cv2.line(leaf_rgb, (cx, int(h * 0.12)), (cx, int(h * 0.88)), vein_color, 2, cv2.LINE_AA)
    for vy in range(int(h * 0.22), int(h * 0.82), 24):
        cv2.line(leaf_rgb, (cx, vy), (cx - 42, vy - 16), vein_color, 1, cv2.LINE_AA)
        cv2.line(leaf_rgb, (cx, vy), (cx + 42, vy - 16), vein_color, 1, cv2.LINE_AA)

    img[leaf_bool] = leaf_rgb[leaf_bool]

    # 4. Synthesize phytopathological lesions & ground-truth mask
    lesion_mask_224 = np.zeros((h, w), dtype=np.float32)

    if disease_id != "healthy_vigorous" and severity > 0.01:
        num_lesions = max(2, int(4 + severity * 18))
        ys, xs = np.where(leaf_bool)
        if len(xs) > 0:
            chosen_indices = rng.choice(len(xs), size=min(num_lesions, len(xs)), replace=False)
            for idx_pt in chosen_indices:
                lx, ly = int(xs[idx_pt]), int(ys[idx_pt])
                rad = int(max(5, rng.integers(7, int(14 + severity * 22))))

                if disease_id in ("tomato_early_blight", "tomato_septoria_spot", "rose_black_spot", "cereal_blast_blight"):
                    # Chlorotic yellow halo + dark necrotic bullseye with concentric rings
                    halo_r = int(rad * 1.45)
                    cv2.circle(img, (lx, ly), halo_r, (188, 176, 42), -1, cv2.LINE_AA)
                    cv2.circle(img, (lx, ly), rad, (92, 58, 30), -1, cv2.LINE_AA)
                    if rad >= 8:
                        cv2.circle(img, (lx, ly), int(rad * 0.65), (58, 36, 18), 1, cv2.LINE_AA)
                        cv2.circle(img, (lx, ly), int(rad * 0.35), (44, 26, 14), 1, cv2.LINE_AA)
                    cv2.circle(lesion_mask_224, (lx, ly), int(rad * 1.2), 1.0, -1)

                elif disease_id in ("tomato_late_blight", "downy_mildew"):
                    # Large water-soaked olive-brown irregular blotches
                    rx_b = int(rad * 1.5)
                    ry_b = int(rad * 1.1)
                    rot = float(rng.uniform(0, 180))
                    cv2.ellipse(img, (lx, ly), (rx_b + 3, ry_b + 3), rot, 0, 360, (125, 132, 68), -1, cv2.LINE_AA)
                    cv2.ellipse(img, (lx, ly), (rx_b, ry_b), rot, 0, 360, (68, 54, 34), -1, cv2.LINE_AA)
                    cv2.ellipse(lesion_mask_224, (lx, ly), (rx_b + 2, ry_b + 2), rot, 0, 360, 1.0, -1)

                elif disease_id == "pepper_bacterial_spot":
                    # Small angular dark bacterial spots with bright yellow halo
                    r_spot = max(4, rad // 2)
                    cv2.circle(img, (lx, ly), r_spot + 3, (196, 182, 46), -1, cv2.LINE_AA)
                    cv2.rectangle(
                        img,
                        (lx - r_spot, ly - r_spot),
                        (lx + r_spot, ly + r_spot),
                        (52, 34, 22),
                        -1,
                    )
                    cv2.circle(lesion_mask_224, (lx, ly), r_spot + 2, 1.0, -1)

                elif disease_id in ("powdery_mildew", "aphids_whiteflies"):
                    # White-gray powdery mycelial patches
                    cv2.circle(img, (lx, ly), rad, (218, 224, 216), -1, cv2.LINE_AA)
                    cv2.circle(lesion_mask_224, (lx, ly), rad, 1.0, -1)

                elif disease_id == "foliar_rust":
                    # Orange-rust urediniospore pustules
                    r_pust = max(4, int(rad * 0.65))
                    cv2.circle(img, (lx, ly), r_pust + 2, (192, 152, 42), -1, cv2.LINE_AA)
                    cv2.circle(img, (lx, ly), r_pust, (186, 86, 24), -1, cv2.LINE_AA)
                    cv2.circle(lesion_mask_224, (lx, ly), r_pust + 1, 1.0, -1)

                elif disease_id == "spider_mites_thrips":
                    # Fine yellow-tan stippling clusters
                    for _ in range(12):
                        sx = int(np.clip(lx + rng.integers(-rad, rad + 1), 0, w - 1))
                        sy = int(np.clip(ly + rng.integers(-rad, rad + 1), 0, h - 1))
                        cv2.circle(img, (sx, sy), 2, (208, 198, 92), -1)
                        cv2.circle(lesion_mask_224, (sx, sy), 3, 1.0, -1)

                else:
                    # Chlorotic/necrotic stress patch (drought, calcium, mosaic, etc.)
                    cv2.circle(img, (lx, ly), rad, (172, 146, 54), -1, cv2.LINE_AA)
                    cv2.circle(lesion_mask_224, (lx, ly), rad, 1.0, -1)

        # Clip lesions strictly to leaf lamina
        lesion_mask_224 = lesion_mask_224 * leaf_bool.astype(np.float32)
        # Re-apply background outside leaf lamina
        img[~leaf_bool] = np.clip(bg[~leaf_bool] + noise[~leaf_bool], 0, 255).astype(np.uint8)

    # Downsample ground-truth lesion mask to static (1, 56, 56)
    mask_56 = cv2.resize(lesion_mask_224, (56, 56), interpolation=cv2.INTER_AREA)
    mask_56_tensor = torch.from_numpy(np.clip(mask_56, 0.0, 1.0)).unsqueeze(0).to(torch.float32)

    leaf_area = float(max(1, np.sum(leaf_bool)))
    lesion_area = float(np.sum(lesion_mask_224 > 0.25))
    alap_pct = round(100.0 * lesion_area / leaf_area, 2)

    image_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
    primitive_targets = get_primitive_target_vector(disease_idx)

    return {
        "rgb_uint8": img,
        "image_rgb": img,
        "image_tensor": image_tensor,
        "lesion_mask": mask_56_tensor,
        "lesion_mask_224": lesion_mask_224,
        "species_label": species_idx,
        "disease_label": disease_idx,
        "primitive_targets": primitive_targets,
        "alap_pct": alap_pct,
        "species_id": species_id,
        "disease_id": disease_id,
    }


def generate_demo_media_samples(output_dir: Path = DEMO_MEDIA_DIR) -> Dict[str, str]:
    """
    Generates and saves canonical demo leaf images and a 4-stage recovery sequence
    in `artifacts/demo_media/` for instant UI and API verification.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    presets = [
        ("tomato_early_blight.png", 0, 1, 0.32, 101),
        ("tomato_late_blight.png", 0, 2, 0.38, 102),
        ("pepper_bacterial_spot.png", 1, 3, 0.28, 103),
        ("powdery_mildew_cucurbit.png", 12, 5, 0.30, 104),
        ("monstera_chlorosis.png", 13, 13, 0.34, 105),
        ("healthy_tomato_canopy.png", 0, 0, 0.0, 106),
        # 4-stage longitudinal recovery sequence (same seed geometry, decreasing severity)
        ("recovery_day_01.png", 0, 1, 0.38, 777),
        ("recovery_day_07.png", 0, 1, 0.24, 777),
        ("recovery_day_14.png", 0, 1, 0.11, 777),
        ("recovery_day_28.png", 0, 0, 0.02, 777),
    ]
    saved_paths: Dict[str, str] = {}
    for filename, sp_idx, dis_idx, sev, seed in presets:
        out_path = output_dir / filename
        sample = synthesize_plant_leaf_sample(
            species_idx=sp_idx,
            disease_idx=dis_idx,
            severity=sev,
            seed=seed,
        )
        Image.fromarray(sample["rgb_uint8"]).save(out_path, format="PNG")
        saved_paths[filename] = str(out_path)
    return saved_paths


class FloraMindVisionDataset(Dataset):
    """
    Multi-Task Plant Vision Dataset supporting both procedural phytopathological
    synthesis and real image folders (`PlantVillage` / `PlantDoc` / custom uploads).

    All items are returned with strictly static shapes:
      - `image`: `(3, 224, 224)` float32
      - `species_label`: `()` int64
      - `disease_label`: `()` int64
      - `primitive_targets`: `(9,)` float32
      - `lesion_mask`: `(1, 56, 56)` float32
    """

    def __init__(
        self,
        num_samples: int = 128,
        seed: int = 42,
        real_data_dir: Optional[Path] = None,
        num_species: int = len(SPECIES_CATALOG),
        num_diseases: int = len(DISEASE_STRESS_CLASSES),
    ) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.num_species = int(num_species)
        self.num_diseases = int(num_diseases)
        self.real_files: List[Path] = []

        if real_data_dir is not None and Path(real_data_dir).exists():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                self.real_files.extend(sorted(Path(real_data_dir).rglob(ext)))

        # Pre-cache synthetic samples in memory for ultra-fast, deterministic TPU/CPU epochs
        self._cache: List[Dict[str, torch.Tensor]] = []
        if not self.real_files:
            for i in range(self.num_samples):
                sp_idx = i % self.num_species
                dis_idx = (i * 3) % self.num_diseases
                sev = 0.0 if dis_idx == 0 else float(0.18 + 0.25 * ((i % 5) / 4.0))
                s = synthesize_plant_leaf_sample(
                    species_idx=sp_idx,
                    disease_idx=dis_idx,
                    severity=sev,
                    seed=self.seed + i,
                )
                self._cache.append(
                    {
                        "image": s["image_tensor"],
                        "species_label": torch.tensor(sp_idx, dtype=torch.long),
                        "disease_label": torch.tensor(dis_idx, dtype=torch.long),
                        "primitive_targets": s["primitive_targets"],
                        "lesion_mask": s["lesion_mask"],
                    }
                )

    def __len__(self) -> int:
        if self.real_files:
            return len(self.real_files)
        return len(self._cache)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if not self.real_files:
            return self._cache[idx % len(self._cache)]

        file_path = self.real_files[idx % len(self.real_files)]
        with Image.open(file_path) as pil_img:
            rgb = pil_img.convert("RGB").resize((STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0

        # Estimate pseudo lesion mask via Excess Green deficit for unannotated folder images
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        exg = (2.0 * g - r - b) / (r + g + b + 1e-5)
        lesion_224 = np.clip((0.12 - exg) * 4.0, 0.0, 1.0).astype(np.float32)
        lesion_56 = cv2.resize(lesion_224, (56, 56), interpolation=cv2.INTER_AREA)

        sp_idx = idx % self.num_species
        dis_idx = idx % self.num_diseases
        return {
            "image": torch.from_numpy(arr).permute(2, 0, 1).contiguous(),
            "species_label": torch.tensor(sp_idx, dtype=torch.long),
            "disease_label": torch.tensor(dis_idx, dtype=torch.long),
            "primitive_targets": get_primitive_target_vector(dis_idx),
            "lesion_mask": torch.from_numpy(lesion_56).unsqueeze(0),
        }


class FloraMindTemporalDataset(Dataset):
    """
    Longitudinal Plant Health & Lesion Progression Dataset for `FloraMindTemporalForecaster`.

    Generates static `(8, 12)` historical observation sequences with `(8,)` padding masks,
    scenario IDs (`0=untreated`, `1=recommended_remediation`, `2=optimal_cultivation`),
    and ground-truth 5-horizon health & ALAP trajectories (`[Day 1, Day 3, Day 7, Day 14, Day 30]`).
    """

    def __init__(self, num_samples: int = 128, seed: int = 123) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self._cache: List[Dict[str, torch.Tensor]] = []

        rng = np.random.default_rng(self.seed)
        horizons = np.array(FORECAST_HORIZONS_DAYS, dtype=np.float32)  # [1, 3, 7, 14, 30]

        for i in range(self.num_samples):
            scenario_id = i % 3
            init_alap = float(rng.uniform(4.0, 48.0))
            init_health = float(np.clip(95.0 - init_alap * 1.15 + rng.normal(0, 3.0), 22.0, 96.0))
            temp_c = float(rng.uniform(16.0, 34.0))
            rh_pct = float(rng.uniform(42.0, 92.0))
            soil_m = float(rng.uniform(30.0, 82.0))
            vpd = float(rng.uniform(0.6, 2.2))

            seq = np.zeros((STATIC_SEQ_LEN, 12), dtype=np.float32)
            mask = np.ones((STATIC_SEQ_LEN,), dtype=bool)
            valid_len = int(rng.integers(3, STATIC_SEQ_LEN + 1))
            start_pos = STATIC_SEQ_LEN - valid_len

            for step_i in range(valid_len):
                pos = start_pos + step_i
                mask[pos] = False
                frac = (step_i + 1) / valid_len
                step_alap = init_alap * (0.75 + 0.25 * frac)
                step_health = init_health * (1.05 - 0.05 * frac)
                seq[pos, 0] = np.clip(step_health / 100.0, 0.05, 0.99)
                seq[pos, 1] = np.clip(step_alap / 100.0, 0.01, 0.95)
                seq[pos, 2] = max(0.05, 0.42 - step_alap * 0.004)
                seq[pos, 3] = max(0.02, 0.28 - step_alap * 0.003)
                seq[pos, 4] = temp_c / 45.0
                seq[pos, 5] = rh_pct / 100.0
                seq[pos, 6] = soil_m / 100.0
                seq[pos, 7] = vpd / 3.5
                seq[pos, 8] = scenario_id / 2.0
                seq[pos, 9] = (step_i * 2.0) / 30.0
                seq[pos, 10] = 1.0
                seq[pos, 11] = 0.0

            if scenario_id == 0:
                target_alap = np.clip(init_alap + horizons * 1.25, 1.0, 92.0)
                target_health = np.clip(init_health - horizons * 1.15, 10.0, 96.0)
            elif scenario_id == 1:
                decay = 1.0 - np.exp(-horizons / 9.0)
                target_alap = np.clip(init_alap * (1.0 - 0.62 * decay), 1.0, 90.0)
                target_health = np.clip(init_health + (89.0 - init_health) * decay, 15.0, 96.0)
            else:
                decay = 1.0 - np.exp(-horizons / 6.5)
                target_alap = np.clip(init_alap * (1.0 - 0.80 * decay), 0.5, 90.0)
                target_health = np.clip(init_health + (95.0 - init_health) * decay, 20.0, 98.5)

            env_context = np.array([temp_c / 45.0, rh_pct / 100.0, soil_m / 100.0, vpd / 3.5], dtype=np.float32)

            self._cache.append(
                {
                    "seq_features": torch.from_numpy(seq),
                    "padding_mask": torch.from_numpy(mask),
                    "scenario_id": torch.tensor(scenario_id, dtype=torch.long),
                    "env_context": torch.from_numpy(env_context),
                    "target_health": torch.from_numpy(target_health.astype(np.float32)),
                    "target_alap": torch.from_numpy(target_alap.astype(np.float32)),
                }
            )

    def __len__(self) -> int:
        return len(self._cache)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self._cache[idx % len(self._cache)]
