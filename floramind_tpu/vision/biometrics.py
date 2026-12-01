"""
Quantitative Computer Vision & Leaf Biometrics Engine for FloraMind TPU.

Provides deterministic image quality gates (Smart Capture Coach), HSV + Excess Green
leaf lamina segmentation, spectral vegetation indices (ExG, VARI, GLI), necrotic and
chlorotic tissue quantification (ALAP %), bounding-box lesion localization, and
base64 HUD overlay rendering.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class LeafBiometricsEngine:
    """
    Deterministic computer vision engine for plant leaf quality assessment,
    lamina segmentation, spectral vegetation indices (ExG, VARI, GLI), and
    Affected Leaf Area Percentage (ALAP) lesion mapping.
    """

    def __init__(
        self,
        min_blur_variance: float = 35.0,
        min_brightness: float = 35.0,
        max_brightness: float = 235.0,
        min_leaf_coverage_pct: float = 12.0,
    ) -> None:
        self.min_blur_variance = min_blur_variance
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_leaf_coverage_pct = min_leaf_coverage_pct

    @staticmethod
    def _ensure_uint8_rgb(image_rgb: np.ndarray) -> np.ndarray:
        """Normalize input array to a valid (H, W, 3) uint8 RGB image."""
        if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
            raise ValueError("Input image_rgb must be a non-empty numpy ndarray.")

        img = image_rgb
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        elif img.ndim == 3 and img.shape[0] == 3 and img.shape[2] != 3:
            # Handle CHW tensor-like layout
            img = np.transpose(img, (1, 2, 0))

        if img.dtype != np.uint8:
            if np.issubdtype(img.dtype, np.floating) and float(np.nanmax(img)) <= 1.05:
                img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)

        return np.ascontiguousarray(img)

    def _segment_leaf_lamina(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Segment the plant leaf lamina from non-plant background using combined
        HSV botanical color ranges, Excess Green (ExG) index thresholding, and
        morphological hole-filling so internal necrotic/chlorotic lesions remain
        inside the leaf mask.

        Returns:
            (leaf_mask_bool, used_fallback)
        """
        h, w = img_rgb.shape[:2]
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        r = img_rgb[:, :, 0].astype(np.float32)
        g = img_rgb[:, :, 1].astype(np.float32)
        b = img_rgb[:, :, 2].astype(np.float32)
        total_rgb = r + g + b + 1e-6
        exg_norm = (2.0 * g - r - b) / total_rgb

        # 1. Healthy green & yellow-green foliage in HSV + ExG
        green_hsv = cv2.inRange(
            img_hsv,
            np.array([24, 28, 25], dtype=np.uint8),
            np.array([96, 255, 252], dtype=np.uint8),
        )
        exg_positive = ((exg_norm > 0.08) & (g > 35)).astype(np.uint8) * 255

        # 2. Chlorotic yellow & necrotic brown/tan tissue attached to the leaf blade
        symptomatic_hsv = cv2.inRange(
            img_hsv,
            np.array([6, 45, 45], dtype=np.uint8),
            np.array([35, 255, 245], dtype=np.uint8),
        )

        raw_mask = cv2.bitwise_or(green_hsv, exg_positive)
        # Only include symptomatic pixels tightly adjacent to or surrounded by green lamina
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        near_green = cv2.dilate(raw_mask, k_dilate, iterations=1)
        attached_lesions = cv2.bitwise_and(symptomatic_hsv, near_green)
        combined = cv2.bitwise_or(raw_mask, attached_lesions)

        # Morphological closing and opening to create a contiguous lamina silhouette
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_close, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_open, iterations=1)

        # Fill internal holes (e.g., dark necrotic centers surrounded by leaf tissue)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros((h, w), dtype=np.uint8)
        if contours:
            min_contour_area = max(32.0, 0.015 * float(h * w))
            valid_contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]
            if not valid_contours:
                valid_contours = [max(contours, key=cv2.contourArea)]
            cv2.drawContours(filled_mask, valid_contours, -1, 255, thickness=cv2.FILLED)

        coverage_ratio = float(np.count_nonzero(filled_mask)) / float(h * w)
        used_fallback = False
        if coverage_ratio < 0.08:
            # Fallback central elliptical lamina region for extreme close-ups or synthetic test patches
            used_fallback = True
            cv2.ellipse(
                filled_mask,
                center=(w // 2, h // 2),
                axes=(max(1, int(w * 0.42)), max(1, int(h * 0.42))),
                angle=0,
                startAngle=0,
                endAngle=360,
                color=255,
                thickness=cv2.FILLED,
            )

        return filled_mask.astype(bool), used_fallback

    def assess_image_quality(self, image_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Compute deterministic image quality metrics and Smart Capture Coach tips.

        Evaluates:
        - Laplacian variance sharpness/blur score
        - Mean brightness / exposure balance
        - Leaf foreground coverage ratio

        Returns:
            Dictionary with `is_acceptable`, `quality_score`, `blur_variance`,
            `brightness_mean`, `leaf_coverage_pct`, and `capture_coach_tips`.
        """
        img_rgb = self._ensure_uint8_rgb(image_rgb)
        h, w = img_rgb.shape[:2]
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

        # Compute Laplacian variance on a standardized 224x224 view for resolution-invariance
        gray_std = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
        laplacian = cv2.Laplacian(gray_std, cv2.CV_64F)
        blur_variance = float(np.var(laplacian))

        brightness_mean = float(np.mean(gray))
        leaf_mask, used_fallback = self._segment_leaf_lamina(img_rgb)
        leaf_coverage_pct = (
            float(np.count_nonzero(leaf_mask)) * 100.0 / float(h * w)
            if not used_fallback
            else 8.0
        )

        tips: List[str] = []

        # Sharpness scoring (0 - 40 pts)
        if blur_variance < self.min_blur_variance:
            sharpness_score = max(5.0, (blur_variance / self.min_blur_variance) * 24.0)
            sharpness_status = "blurry"
            tips.append(
                "Hold the camera steady 15-25 cm from the symptomatic leaf and tap to focus on lesion margins to reduce motion blur."
            )
        elif blur_variance < 90.0:
            sharpness_score = 24.0 + ((blur_variance - self.min_blur_variance) / (90.0 - self.min_blur_variance)) * 12.0
            sharpness_status = "slightly_soft"
        else:
            sharpness_score = min(40.0, 36.0 + min(4.0, (blur_variance - 90.0) / 150.0))
            sharpness_status = "sharp"

        # Exposure scoring (0 - 30 pts)
        if brightness_mean < self.min_brightness:
            exposure_score = max(4.0, (brightness_mean / self.min_brightness) * 18.0)
            exposure_status = "underexposed"
            tips.append(
                "Scene is underexposed. Move into diffuse natural daylight and avoid casting a phone shadow across the leaf lamina."
            )
        elif brightness_mean > self.max_brightness:
            exposure_score = max(6.0, ((255.0 - brightness_mean) / (255.0 - self.max_brightness)) * 18.0)
            exposure_status = "overexposed"
            tips.append(
                "Direct glare detected on the leaf cuticle. Tilt the leaf slightly or shade harsh midday sun to preserve chlorotic hue accuracy."
            )
        else:
            # Peak around 115 - 145 brightness
            dist_from_ideal = abs(brightness_mean - 128.0)
            exposure_score = max(20.0, 30.0 - (dist_from_ideal / 95.0) * 10.0)
            exposure_status = "optimal"

        # Leaf framing / foreground coverage scoring (0 - 30 pts)
        if leaf_coverage_pct < self.min_leaf_coverage_pct:
            coverage_score = max(5.0, (leaf_coverage_pct / self.min_leaf_coverage_pct) * 18.0)
            framing_status = "leaf_too_small"
            tips.append(
                "Move closer so the target leaf fills at least 35-70% of the frame, isolating it from background soil or clutter."
            )
        elif leaf_coverage_pct < 28.0:
            coverage_score = 20.0 + ((leaf_coverage_pct - self.min_leaf_coverage_pct) / 16.0) * 7.0
            framing_status = "acceptable"
        else:
            coverage_score = min(30.0, 27.0 + min(3.0, (leaf_coverage_pct - 28.0) / 25.0))
            framing_status = "optimal"

        # Always provide a botanical pro-tip for comprehensive multi-angle inspection
        if not tips:
            tips.append(
                "Framing and illumination are optimal. For high-confidence pest/mildew differential diagnosis, also inspect the abaxial (underside) leaf veins and stomata."
            )
        else:
            tips.append(
                "Smart Capture Coach: Flip the leaf to check the abaxial (underside) surface along the midrib for mites, aphids, rust pustules, or downy mildew sporulation."
            )

        quality_score = float(np.clip(sharpness_score + exposure_score + coverage_score, 0.0, 100.0))
        is_acceptable = bool(
            quality_score >= 45.0
            and blur_variance >= (self.min_blur_variance * 0.55)
            and 20.0 <= brightness_mean <= 245.0
        )

        return {
            "is_acceptable": is_acceptable,
            "quality_score": round(quality_score, 2),
            "blur_variance": round(blur_variance, 2),
            "brightness_mean": round(brightness_mean, 2),
            "leaf_coverage_pct": round(leaf_coverage_pct, 2),
            "sharpness_status": sharpness_status,
            "exposure_status": exposure_status,
            "framing_status": framing_status,
            "capture_coach_tips": tips,
        }

    def compute_biometrics_and_lesion_mask(
        self,
        image_rgb: np.ndarray,
        neural_lesion_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Segment the leaf lamina, compute deterministic spectral vegetation indices
        (ExG, VARI, GLI), quantify chlorotic and necrotic percentages, fuse with
        optional neural segmentation predictions to determine Affected Leaf Area
        Percentage (ALAP), extract lesion bounding boxes, and render an annotated
        base64 PNG overlay.
        """
        img_rgb = self._ensure_uint8_rgb(image_rgb)
        h, w = img_rgb.shape[:2]

        leaf_mask, _ = self._segment_leaf_lamina(img_rgb)
        leaf_pixel_count = max(1, int(np.count_nonzero(leaf_mask)))

        r = img_rgb[:, :, 0].astype(np.float32)
        g = img_rgb[:, :, 1].astype(np.float32)
        b = img_rgb[:, :, 2].astype(np.float32)
        eps = 1e-5

        # Spectral Vegetation Indices per pixel
        exg_map = (2.0 * g - r - b) / (r + g + b + eps)
        vari_denom = g + r - b
        vari_denom_safe = np.where(np.abs(vari_denom) < 4.0, np.sign(vari_denom + eps) * 4.0, vari_denom)
        vari_map = np.clip((g - r) / vari_denom_safe, -1.0, 1.0)
        gli_map = (2.0 * g - r - b) / (2.0 * g + r + b + eps)

        exg_leaf = exg_map[leaf_mask]
        vari_leaf = vari_map[leaf_mask]
        gli_leaf = gli_map[leaf_mask]

        exg_index = float(np.clip(np.mean(exg_leaf), -0.5, 1.0))
        vari_index = float(np.clip(np.mean(vari_leaf), -1.0, 1.0))
        gli_index = float(np.clip(np.mean(gli_leaf), -0.5, 1.0))

        # HSV and RGB rules for Chlorosis vs. Necrosis within the segmented leaf lamina
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hue = img_hsv[:, :, 0]
        sat = img_hsv[:, :, 1]
        val = img_hsv[:, :, 2]

        # Chlorosis: yellowish / pale green-yellow tissue where red approaches green (R >= 0.70 * G)
        chlorosis_mask = (
            leaf_mask
            & (hue >= 16)
            & (hue <= 36)
            & (sat >= 42)
            & (val >= 75)
            & (r >= g * 0.70)
        )

        # Necrosis: brown, dark brown, tan, black, or water-soaked lesion tissue (or powdery white spots)
        brown_necrosis = (
            leaf_mask
            & (
                ((hue < 18) & (sat >= 32) & (val >= 18) & (val <= 200))
                | ((val < 62) & (exg_map < 0.10) & (r >= b))
                | ((r > g * 0.96) & (exg_map < 0.08) & (r >= b))
            )
        )
        powdery_or_stipple = (
            leaf_mask
            & (sat < 35)
            & (val > 195)
            & (exg_map < 0.06)
        )
        necrosis_mask = (brown_necrosis | powdery_or_stipple) & (~chlorosis_mask)

        # Fuse optional neural lesion probability / binary mask from FloraMindUniversalVisionNet
        neural_mask_resized = np.zeros((h, w), dtype=np.float32)
        if neural_lesion_mask is not None:
            nm = np.asarray(neural_lesion_mask, dtype=np.float32)
            nm = np.squeeze(nm)
            if nm.ndim == 2 and nm.size > 0:
                if float(np.nanmax(nm)) > 1.05 or float(np.nanmin(nm)) < -0.05:
                    # Apply sigmoid if raw logits were passed
                    nm = 1.0 / (1.0 + np.exp(-np.clip(nm, -15.0, 15.0)))
                neural_mask_resized = cv2.resize(nm, (w, h), interpolation=cv2.INTER_LINEAR)
                neural_mask_resized = np.clip(neural_mask_resized, 0.0, 1.0)

        hsv_lesion_float = (chlorosis_mask | necrosis_mask).astype(np.float32)
        if neural_lesion_mask is not None:
            # Blend deterministic HSV pathology mask (70% weight) with neural activation (30% weight)
            # Only activate neural pixels that also exhibit reduced chlorophyll vigor (exg_map < 0.24)
            neural_gated = np.where(exg_map < 0.24, neural_mask_resized, neural_mask_resized * 0.35)
            combined_lesion_prob = np.where(
                leaf_mask,
                0.70 * hsv_lesion_float + 0.30 * neural_gated,
                0.0,
            )
            lesion_mask = leaf_mask & (combined_lesion_prob >= 0.42)
        else:
            combined_lesion_prob = hsv_lesion_float
            lesion_mask = chlorosis_mask | necrosis_mask

        # Clean tiny 1-2px isolated noise specks in lesion mask
        k_lesion = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        lesion_mask_u8 = cv2.morphologyEx(
            lesion_mask.astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            k_lesion,
            iterations=1,
        )
        lesion_mask = (lesion_mask_u8 > 0) & leaf_mask
        chlorosis_mask = chlorosis_mask & lesion_mask
        necrosis_mask = lesion_mask & (~chlorosis_mask)

        chlorosis_pct = float(np.count_nonzero(chlorosis_mask)) * 100.0 / float(leaf_pixel_count)
        necrosis_pct = float(np.count_nonzero(necrosis_mask)) * 100.0 / float(leaf_pixel_count)
        alap_pct = float(np.clip(chlorosis_pct + necrosis_pct, 0.0, 100.0))

        # Quantitative 0-100 Biometric Health Score combining (100 - ALAP) and ExG/VARI chlorophyll vigor
        vigor_scale = float(np.clip(1.0 - (alap_pct / 12.0), 0.0, 1.0))
        vigor_bonus = float(np.clip((exg_index - 0.25) * 12.0 + vari_index * 6.0, -8.0, 4.5)) * vigor_scale
        necrosis_penalty = necrosis_pct * 0.35  # Necrotic tissue weighs more heavily than mild chlorosis
        raw_health = (100.0 - (alap_pct * 1.12) - necrosis_penalty) + vigor_bonus
        health_score = float(np.clip(raw_health, 2.0, 99.5))

        if alap_pct < 3.0:
            severity_tier = "healthy"
        elif alap_pct < 12.0:
            severity_tier = "mild"
        elif alap_pct < 28.0:
            severity_tier = "moderate"
        elif alap_pct < 50.0:
            severity_tier = "severe"
        else:
            severity_tier = "critical"

        # Extract bounding boxes of main symptomatic lesion regions
        lesion_bboxes: List[List[Any]] = []
        lesion_regions_detail: List[Dict[str, Any]] = []
        k_merge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        merged_lesions = cv2.dilate(lesion_mask.astype(np.uint8) * 255, k_merge, iterations=1)
        contours, _ = cv2.findContours(merged_lesions, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_box_area = max(16.0, 0.002 * float(h * w))
        sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for contour in sorted_contours[:8]:
            area = cv2.contourArea(contour)
            if area < min_box_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            roi_nec = np.count_nonzero(necrosis_mask[by : by + bh, bx : bx + bw])
            roi_chl = np.count_nonzero(chlorosis_mask[by : by + bh, bx : bx + bw])
            if roi_nec >= roi_chl:
                label = "necrotic_lesion" if area > 0.015 * (h * w) else "focal_necrosis"
            else:
                label = "chlorotic_halo"
            lesion_bboxes.append([int(bx), int(by), int(bw), int(bh), label])
            lesion_regions_detail.append(
                {
                    "bbox": [int(bx), int(by), int(bw), int(bh)],
                    "severity_label": label,
                    "area_px": int(area),
                }
            )

        overlay_base64_png = self._render_biometric_hud_overlay(
            img_rgb=img_rgb,
            leaf_mask=leaf_mask,
            chlorosis_mask=chlorosis_mask,
            necrosis_mask=necrosis_mask,
            lesion_bboxes=lesion_bboxes,
            alap_pct=alap_pct,
            exg_index=exg_index,
            vari_index=vari_index,
            health_score=health_score,
        )

        quality_report = self.assess_image_quality(img_rgb)

        return {
            "exg_index": round(exg_index, 4),
            "vari_index": round(vari_index, 4),
            "gli_index": round(gli_index, 4),
            "chlorosis_pct": round(chlorosis_pct, 2),
            "necrosis_pct": round(necrosis_pct, 2),
            "alap_pct": round(alap_pct, 2),
            "health_score": round(health_score, 1),
            "severity_tier": severity_tier,
            "leaf_coverage_pct": round(float(leaf_pixel_count) * 100.0 / float(h * w), 2),
            "lesion_bboxes": lesion_bboxes,
            "lesion_regions_detail": lesion_regions_detail,
            "overlay_base64_png": overlay_base64_png,
            "quality_assessment": quality_report,
        }

    def _render_biometric_hud_overlay(
        self,
        img_rgb: np.ndarray,
        leaf_mask: np.ndarray,
        chlorosis_mask: np.ndarray,
        necrosis_mask: np.ndarray,
        lesion_bboxes: List[List[Any]],
        alap_pct: float,
        exg_index: float,
        vari_index: float,
        health_score: float,
    ) -> str:
        """
        Render a high-clarity semi-transparent lesion segmentation heatmap,
        lamina contour outline, bounding boxes, and quantitative biometric HUD bar,
        returning a `data:image/png;base64,...` data URL.
        """
        # Standardize canvas to at least 360x360 so HUD text is crisp
        h, w = img_rgb.shape[:2]
        target_w = max(380, w)
        target_h = max(380, h)
        scale_x = target_w / float(w)
        scale_y = target_h / float(h)

        canvas_rgb = cv2.resize(img_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        leaf_m = cv2.resize(leaf_mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
        chl_m = cv2.resize(chlorosis_mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
        nec_m = cv2.resize(necrosis_mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0

        overlay = canvas_rgb.copy()
        # Slightly dim non-leaf background to spotlight the segmented lamina
        bg_mask = ~leaf_m
        overlay[bg_mask] = (overlay[bg_mask].astype(np.float32) * 0.65).astype(np.uint8)

        # Color-code chlorosis (amber/gold) and necrosis (crimson/magenta-red)
        overlay[chl_m] = np.array([255, 200, 30], dtype=np.uint8)
        overlay[nec_m] = np.array([235, 45, 55], dtype=np.uint8)

        blended = cv2.addWeighted(canvas_rgb, 0.64, overlay, 0.36, 0)

        # Draw emerald leaf lamina contour
        leaf_contours, _ = cv2.findContours(
            leaf_m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(blended, leaf_contours, -1, (46, 213, 115), 2, lineType=cv2.LINE_AA)

        # Draw lesion bounding boxes
        for box in lesion_bboxes[:6]:
            bx, by, bw, bh, label = box
            sx = int(round(bx * scale_x))
            sy = int(round(by * scale_y))
            sw = int(round(bw * scale_x))
            sh = int(round(bh * scale_y))
            color = (255, 71, 87) if "necrotic" in str(label) else (255, 190, 40)
            cv2.rectangle(blended, (sx, sy), (sx + sw, sy + sh), color, 2, lineType=cv2.LINE_AA)
            tag = "NECROSIS" if "necrotic" in str(label) else "CHLOROSIS"
            cv2.rectangle(
                blended,
                (sx, max(28, sy - 16)),
                (min(target_w - 2, sx + 74), max(44, sy)),
                (18, 26, 22),
                thickness=cv2.FILLED,
            )
            cv2.putText(
                blended,
                tag,
                (sx + 4, max(40, sy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                color,
                1,
                cv2.LINE_AA,
            )

        # Top HUD banner
        hud_h = 34
        sub_banner = blended[0:hud_h, 0:target_w].astype(np.float32)
        dark_bar = np.full_like(sub_banner, 18.0)
        blended[0:hud_h, 0:target_w] = (0.22 * sub_banner + 0.78 * dark_bar).astype(np.uint8)

        hud_text = (
            f"ALAP: {alap_pct:.1f}% | ExG: {exg_index:+.2f} | "
            f"VARI: {vari_index:+.2f} | Health: {health_score:.0f}/100"
        )
        cv2.putText(
            blended,
            hud_text,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (230, 250, 238),
            1,
            cv2.LINE_AA,
        )

        bgr_out = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
        ok, png_buf = cv2.imencode(".png", bgr_out)
        if not ok:
            return ""
        b64_str = base64.b64encode(png_buf.tobytes()).decode("ascii")
        return f"data:image/png;base64,{b64_str}"
