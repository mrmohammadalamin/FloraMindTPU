"""
Multi-Frame Plant Video Tracking & Keyframe Selection Engine for FloraMind TPU.

Processes uploaded plant videos (MP4, MOV, WebM, AVI, MKV) using OpenCV (`cv2.VideoCapture`),
samples evenly spaced keyframes across the clip, evaluates quantitative leaf biometrics
(`ExG`, `VARI`, `GLI`, `ALAP %`, image sharpness & leaf coverage) on every keyframe,
tracks canopy health stability/variation across the video, and auto-selects the sharpest,
highest-coverage hero frame for full TPU vision & 30-day temporal analysis.
"""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from floramind_tpu.vision.biometrics import LeafBiometricsEngine

MAX_VIDEO_UPLOAD_BYTES: int = 50 * 1024 * 1024  # 50 MB max video clip


class PlantVideoTrackingEngine:
    """
    Extracts keyframes from any uploaded plant video, computes per-frame leaf biometrics,
    tracks symptom consistency across timestamps, and selects the optimal hero frame.
    """

    def __init__(self, biometrics_engine: Optional[LeafBiometricsEngine] = None) -> None:
        self.biometrics = biometrics_engine or LeafBiometricsEngine()

    @staticmethod
    def _encode_thumbnail_base64(image_rgb: np.ndarray, size: Tuple[int, int] = (176, 132)) -> str:
        thumb_rgb = cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)
        thumb_bgr = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", thumb_bgr)
        if not ok:
            return ""
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def extract_keyframes_from_bytes(
        self,
        video_bytes: bytes,
        filename: str = "plant_video.mp4",
        max_keyframes: int = 6,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Decodes raw video bytes via OpenCV `VideoCapture` and extracts up to `max_keyframes`
        evenly spaced RGB keyframes along with video metadata (fps, duration, resolution).
        """
        if not video_bytes or len(video_bytes) < 64:
            raise ValueError("Uploaded video payload is empty or too small to decode.")
        if len(video_bytes) > MAX_VIDEO_UPLOAD_BYTES:
            raise ValueError(
                f"Video size ({len(video_bytes) / (1024 * 1024):.1f} MB) exceeds the 50 MB upload limit."
            )

        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".webm", ".mov", ".m4v", ".avi", ".mkv", ".ogv", ".3gp"}:
            suffix = ".mp4"

        tmp_path: Optional[str] = None
        cap: Optional[cv2.VideoCapture] = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                raise ValueError(
                    f"Unable to decode video '{filename}'. Please upload a standard MP4, WebM, MOV, or AVI clip."
                )

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.1 or fps > 240.0:
                fps = 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            sampled: List[Dict[str, Any]] = []

            if total_frames > 0:
                n_samples = min(max_keyframes, max(1, total_frames))
                if n_samples == 1:
                    target_indices = [0]
                else:
                    # Sample from 5% to 92% of the clip to avoid black intro/outro frames
                    start_idx = max(0, int(total_frames * 0.05))
                    end_idx = max(start_idx, int(total_frames * 0.92))
                    target_indices = sorted(
                        {int(round(x)) for x in np.linspace(start_idx, end_idx, num=n_samples)}
                    )

                for f_idx in target_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        continue
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    # Cap large 4K phone video frames cleanly to 720px max edge for fast biometrics
                    h_f, w_f = frame_rgb.shape[:2]
                    max_dim = max(h_f, w_f)
                    if max_dim > 720:
                        scale = 720.0 / max_dim
                        frame_rgb = cv2.resize(
                            frame_rgb,
                            (max(64, int(w_f * scale)), max(64, int(h_f * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                    sampled.append(
                        {
                            "frame_index": int(f_idx),
                            "timestamp_sec": round(f_idx / fps, 2),
                            "image_rgb": frame_rgb,
                        }
                    )

            # Sequential fallback for WebM/streaming containers that don't report CAP_PROP_FRAME_COUNT
            if not sampled:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                all_frames: List[Tuple[int, np.ndarray]] = []
                idx = 0
                while idx < 360:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    if idx % 10 == 0 or len(all_frames) < max_keyframes:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        h_f, w_f = frame_rgb.shape[:2]
                        if max(h_f, w_f) > 720:
                            scale = 720.0 / max(h_f, w_f)
                            frame_rgb = cv2.resize(
                                frame_rgb,
                                (max(64, int(w_f * scale)), max(64, int(h_f * scale))),
                                interpolation=cv2.INTER_AREA,
                            )
                        all_frames.append((idx, frame_rgb))
                    idx += 1

                if not all_frames:
                    raise ValueError(
                        f"No readable video frames found in '{filename}'. Try converting to H.264 MP4 or uploading a photo."
                    )

                pick_positions = sorted(
                    {
                        int(round(x))
                        for x in np.linspace(0, len(all_frames) - 1, num=min(max_keyframes, len(all_frames)))
                    }
                )
                for p in pick_positions:
                    f_idx, f_rgb = all_frames[p]
                    sampled.append(
                        {
                            "frame_index": int(f_idx),
                            "timestamp_sec": round(f_idx / fps, 2),
                            "image_rgb": f_rgb,
                        }
                    )
                total_frames = max(total_frames, idx)

            duration_sec = round(total_frames / fps, 2) if total_frames > 0 else round(
                sampled[-1]["timestamp_sec"], 2
            )
            video_meta = {
                "filename": filename,
                "fps": round(fps, 2),
                "total_frames_in_clip": int(total_frames),
                "duration_sec": max(0.1, duration_sec),
                "resolution": [int(width), int(height)],
                "keyframes_extracted": len(sampled),
                "decoder_backend": "opencv_video_capture",
            }
            return sampled, video_meta
        finally:
            if cap is not None:
                cap.release()
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def track_plant_across_keyframes(
        self,
        keyframes: List[Dict[str, Any]],
        video_meta: Dict[str, Any],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Runs LeafBiometricsEngine across every extracted video keyframe, computes
        clip-wide plant health tracking telemetry, and selects the sharpest/highest-coverage
        hero frame for deep TPU vision + 30-day temporal modeling.
        """
        if not keyframes:
            raise ValueError("Cannot run video tracking on an empty keyframe list.")

        tracked_frames: List[Dict[str, Any]] = []
        best_score = -1.0
        best_idx = 0

        for i, kf in enumerate(keyframes):
            img_rgb = kf["image_rgb"]
            qa = self.biometrics.assess_image_quality(img_rgb)
            bio = self.biometrics.compute_biometrics_and_lesion_mask(img_rgb)

            # Hero frame selection score balances optical sharpness with leaf foreground coverage
            hero_score = 0.55 * float(qa["quality_score"]) + 0.45 * min(100.0, float(qa["leaf_coverage_pct"]) * 1.4)
            if hero_score > best_score:
                best_score = hero_score
                best_idx = i

            tracked_frames.append(
                {
                    "keyframe_number": i + 1,
                    "frame_index": int(kf.get("frame_index", i)),
                    "timestamp_sec": float(kf.get("timestamp_sec", round(i * 0.5, 2))),
                    "quality_score": round(float(qa["quality_score"]), 1),
                    "leaf_coverage_pct": round(float(qa["leaf_coverage_pct"]), 1),
                    "health_score": round(float(bio["health_score"]), 1),
                    "alap_pct": round(float(bio["alap_pct"]), 2),
                    "exg_index": round(float(bio["exg_index"]), 3),
                    "vari_index": round(float(bio["vari_index"]), 3),
                    "severity_tier": bio.get("severity_tier", "moderate"),
                    "thumbnail_base64_png": self._encode_thumbnail_base64(img_rgb),
                    "is_best_hero_frame": False,
                }
            )

        tracked_frames[best_idx]["is_best_hero_frame"] = True
        hero_rgb = keyframes[best_idx]["image_rgb"]

        health_vals = [f["health_score"] for f in tracked_frames]
        alap_vals = [f["alap_pct"] for f in tracked_frames]
        exg_vals = [f["exg_index"] for f in tracked_frames]

        mean_health = round(float(np.mean(health_vals)), 1)
        mean_alap = round(float(np.mean(alap_vals)), 2)
        mean_exg = round(float(np.mean(exg_vals)), 3)
        health_std = float(np.std(health_vals)) if len(health_vals) > 1 else 0.0
        consistency_pct = round(max(45.0, min(99.5, 100.0 - health_std * 2.1)), 1)

        best_tf = tracked_frames[best_idx]
        if health_std <= 7.0:
            tracking_verdict = (
                f"Consistent canopy signal tracked across {len(tracked_frames)} video keyframes "
                f"(mean Health {mean_health}/100, mean ALAP {mean_alap}%). "
                f"Auto-selected sharpest hero frame #{best_tf['keyframe_number']} at t={best_tf['timestamp_sec']}s."
            )
        else:
            tracking_verdict = (
                f"Multi-angle canopy variance detected across {len(tracked_frames)} keyframes "
                f"(Health range {min(health_vals):.1f}–{max(health_vals):.1f}/100, ALAP {min(alap_vals):.1f}%–{max(alap_vals):.1f}%). "
                f"Hero frame #{best_tf['keyframe_number']} (t={best_tf['timestamp_sec']}s) selected for full TPU pathology assessment."
            )

        tracking_report = {
            "is_video_analysis": True,
            "video_metadata": video_meta,
            "frames_analyzed": len(tracked_frames),
            "best_frame_index": best_idx,
            "best_keyframe_number": best_tf["keyframe_number"],
            "best_frame_timestamp_sec": best_tf["timestamp_sec"],
            "clip_summary": {
                "mean_health_score": mean_health,
                "min_health_score": round(min(health_vals), 1),
                "max_health_score": round(max(health_vals), 1),
                "mean_alap_pct": mean_alap,
                "mean_exg_index": mean_exg,
                "canopy_consistency_pct": consistency_pct,
                "tracking_verdict": tracking_verdict,
            },
            "tracked_keyframes": tracked_frames,
        }
        return hero_rgb, tracking_report
