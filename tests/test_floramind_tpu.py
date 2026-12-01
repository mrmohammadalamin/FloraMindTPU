"""
Comprehensive End-to-End Automated Verification Suite for FloraMind TPU.
Tests:
1. TorchTPU (`torch_xla` PJRT) Device Manager, Static Bucketed Batching & Zero Recompilations
2. Multi-Task Vision Teacher (`FloraMindUniversalVisionNet`), Distilled Student (`FloraMindLiteRTStudentNet`),
   and Longitudinal Forecaster (`FloraMindTemporalForecaster`)
3. Continual Custom Species TPU Fine-Tuning, LiteRT / INT8 Export & SHA-256 Integrity Verification
4. OpenCV Quantitative Leaf Biometrics (`ExG`, `VARI`, `GLI`, `ALAP`) & ORB/RANSAC Homography Time-Lapse Engine
5. Universal Any-Plant RAG, Microclimate VPD/DSV Physics & Botanical Safety/Toxicity Guardrails
6. Full FastAPI Backend & 6-Studio PWA Frontend Endpoints (`/api/v1/*`)
"""

from __future__ import annotations

import base64
import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from floramind_tpu.api.app import app
from floramind_tpu.config import FORECAST_HORIZONS_DAYS, STATIC_IMAGE_SIZE, UNIVERSAL_SYMPTOM_PRIMITIVES
from floramind_tpu.intelligence import (
    BotanicalSafetyAndSecurityGuard,
    MicroclimateAndSensorEngine,
    UniversalBotanicalRAGEngine,
)
from floramind_tpu.tpu import (
    FloraMindLiteRTStudentNet,
    FloraMindTemporalForecaster,
    FloraMindTPUTrainer,
    FloraMindUniversalVisionNet,
    TPUDeviceManager,
    export_student_to_litert,
    forecast_all_scenarios,
    pad_to_static_bucket,
    synthesize_plant_leaf_sample,
    unpad_from_static_bucket,
)
from floramind_tpu.vision import LeafBiometricsEngine, RecoveryTimeLapseEngine

client = TestClient(app)


def test_tpu_device_manager_and_static_bucket_padding():
    dm = TPUDeviceManager(prefer_bf16=True)
    meta = dm.get_hardware_metadata()
    assert "backend" in meta
    assert meta["static_image_size"] == [STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE]

    # Verify static bucket padding guarantees fixed batch sizes B in (1, 8, 32, 64)
    raw_batch = torch.randn(3, 3, STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE)
    padded, orig_b = pad_to_static_bucket(
        raw_batch, buckets=(1, 8, 32, 64), return_original_size=True
    )
    assert orig_b == 3
    assert tuple(padded.shape) == (8, 3, STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE)

    unpadded = unpad_from_static_bucket(padded, orig_b)
    assert tuple(unpadded.shape) == (3, 3, STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE)
    assert torch.allclose(raw_batch, unpadded)


def test_teacher_student_and_temporal_models_static_shapes():
    teacher = FloraMindUniversalVisionNet()
    student = FloraMindLiteRTStudentNet()
    temporal = FloraMindTemporalForecaster()

    x = torch.randn(2, 3, STATIC_IMAGE_SIZE, STATIC_IMAGE_SIZE)
    t_out = teacher(x)
    s_out = student(x)

    for out in (t_out, s_out):
        assert out["species_logits"].shape == (2, teacher.num_species)
        assert out["disease_logits"].shape == (2, teacher.num_diseases)
        assert out["primitive_logits"].shape == (2, len(UNIVERSAL_SYMPTOM_PRIMITIVES))
        assert out["lesion_mask"].shape == (2, 1, 56, 56)
        assert out["attention_map"].shape == (2, 14, 14)

    # Verify flat tuple export for LiteRT
    tuple_out = student.forward_litert_tuple(x)
    assert len(tuple_out) == 4

    # Verify 30-day counterfactual temporal forecast across all 3 scenarios
    forecast = forecast_all_scenarios(
        current_health=64.0,
        current_alap=18.5,
        disease_type="fungal",
        temp_c=26.5,
        rh_pct=84.0,
        soil_moisture_pct=58.0,
        vpd_kpa=0.62,
        model=temporal,
    )
    assert forecast["is_simulated_forecast"] is True
    assert forecast["horizons_days"] == FORECAST_HORIZONS_DAYS
    assert set(forecast["scenarios"].keys()) == {"untreated", "recommended_remediation", "optimal_cultivation"}

    # Recommended remediation and optimal cultivation must outperform untreated by Day 30
    untreated_d30 = forecast["scenarios"]["untreated"]["health_trajectory"][-1]
    remediated_d30 = forecast["scenarios"]["recommended_remediation"]["health_trajectory"][-1]
    optimal_d30 = forecast["scenarios"]["optimal_cultivation"]["health_trajectory"][-1]
    assert optimal_d30 >= remediated_d30 > untreated_d30


def test_continual_custom_species_finetuning_and_litert_export():
    trainer = FloraMindTPUTrainer()
    initial_species = trainer.teacher.num_species

    ft_report = trainer.fine_tune_custom_species(
        common_name="Dragon Fruit (Pitaya)",
        scientific_name="Selenicereus undatus",
        family="Cactaceae",
        category="Fruit & Berry Horticulture",
        epochs=2,
    )
    assert ft_report["status"] == "fine_tuned_and_registered"
    assert ft_report["num_species_total"] == initial_species + 1
    assert ft_report["recompilations_count"] == 0

    export_report = export_student_to_litert(
        student_model=trainer.student,
        teacher_model=trainer.teacher,
    )
    assert "variants" in export_report or "artifacts" in export_report


def test_leaf_biometrics_and_recovery_timelapse_homography():
    bio_engine = LeafBiometricsEngine()
    tl_engine = RecoveryTimeLapseEngine()

    day1_sample = synthesize_plant_leaf_sample(species_idx=0, disease_idx=1, severity=0.45, seed=42)
    day14_sample = synthesize_plant_leaf_sample(species_idx=0, disease_idx=1, severity=0.06, seed=42)

    q_rep = bio_engine.assess_image_quality(day1_sample["image_rgb"])
    assert 0.0 <= q_rep["quality_score"] <= 100.0
    assert isinstance(q_rep["capture_coach_tips"], list) and len(q_rep["capture_coach_tips"]) >= 1

    b1 = bio_engine.compute_biometrics_and_lesion_mask(
        day1_sample["image_rgb"],
        neural_lesion_mask=day1_sample["lesion_mask"].squeeze(0).numpy(),
    )
    b14 = bio_engine.compute_biometrics_and_lesion_mask(
        day14_sample["image_rgb"],
        neural_lesion_mask=day14_sample["lesion_mask"].squeeze(0).numpy(),
    )
    assert b1["alap_pct"] > b14["alap_pct"]
    assert b14["health_score"] > b1["health_score"]
    assert b1["overlay_base64_png"].startswith("data:image/png;base64,")

    aligned_rgb, align_meta = tl_engine.align_image_to_reference(
        day1_sample["image_rgb"],
        day14_sample["image_rgb"],
    )
    assert aligned_rgb.shape == day1_sample["image_rgb"].shape
    assert "inlier_matches" in align_meta


def test_microclimate_rag_and_safety_guardrails():
    mc_engine = MicroclimateAndSensorEngine()
    rag = UniversalBotanicalRAGEngine()
    guard = BotanicalSafetyAndSecurityGuard()

    mc = mc_engine.evaluate_microclimate(
        temp_c=25.0,
        relative_humidity_pct=88.0,
        leaf_wetness_hours=11.0,
        rainfall_mm=8.0,
        soil_moisture_pct=62.0,
        soil_ph=6.4,
    )
    assert mc["vpd_kpa"] > 0.0
    assert mc["dsv_score_0_100"] > 35.0

    # Test open-world unseen plant species support ("any kind of plant")
    unseen_bundle = rag.retrieve_species_and_remediation(
        species_id_or_name="Mangifera indica (Alphonso Mango Tree)",
        condition_id="powdery_mildew",
        primitives=["white_powdery_mycelia"],
    )
    assert "Mangifera" in unseen_bundle["species"]["scientific_name"]
    assert len(unseen_bundle["condition"]["ipm_remediation_plan"]) >= 3

    # Test safety & epistemic envelope
    env = guard.build_safety_and_epistemic_envelope(
        species_record=unseen_bundle["species"],
        detected_condition=unseen_bundle["condition"],
        confidence=0.91,
        is_simulation=False,
        is_recorded_recovery=False,
    )
    assert env["is_confirmed_lab_diagnosis"] is False
    assert env["assessment_epistemic_type"] == "visual_symptom_assessment"
    assert "Never consume" in env["consumption_safety_notice"]


def test_fastapi_endpoints_end_to_end():
    # 1. Root PWA HTML
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "FloraMind TPU" in r_root.text

    # 2. Health endpoint
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    h_data = r_health.json()
    assert h_data["status"] == "ok"
    assert h_data["universal_species_count"] >= 16

    # 3. Multimodal Analyze (Preset + Open-World User Species Hint)
    r_an = client.post(
        "/api/v1/analyze",
        json={
            "preset_sample_id": "tomato_early_blight",
            "inference_mode": "hybrid_cascade",
            "strip_exif_gps": True,
            "microclimate": {
                "temperature_c": 26.5,
                "humidity_pct": 83.0,
                "rainfall_mm_24h": 5.0,
                "leaf_wetness_hours": 9.0,
                "soil_moisture_pct": 60.0,
            },
        },
    )
    assert r_an.status_code == 200
    an_data = r_an.json()
    assert an_data["is_confirmed_lab_diagnosis"] is False
    assert an_data["plant_identification"]["species_id"] == "solanum_lycopersicum"
    assert an_data["predictive_30d_forecast"]["is_simulated_forecast"] is True
    assert len(an_data["ipm_remediation_plan"]) >= 3
    med_guide = an_data["medication_and_treatment_guide"]
    assert med_guide["plain_disease_label"]
    assert med_guide["necrotic_box_label"]
    assert med_guide["immediate_action_headline"]
    assert len(med_guide["medications"]) >= 2
    assert len(med_guide["step_by_step_visual_process"]) >= 4

    # 4. Analyze with Base64 Uploaded Image & Open-World Plant Hint
    synth = synthesize_plant_leaf_sample(species_idx=2, disease_idx=2, severity=0.35, seed=77)
    _, png_buf = cv2.imencode(".png", cv2.cvtColor(synth["image_rgb"], cv2.COLOR_RGB2BGR))
    b64_str = "data:image/png;base64," + base64.b64encode(png_buf.tobytes()).decode("ascii")
    r_custom_img = client.post(
        "/api/v1/analyze",
        json={
            "image_base64": b64_str,
            "user_species_hint": "Coffea arabica (Highland Arabica Coffee)",
            "inference_mode": "edge_litert_student",
        },
    )
    assert r_custom_img.status_code == 200
    assert "Coffea" in r_custom_img.json()["plant_identification"]["scientific_name"]

    # 5. 30-Day Counterfactual Simulator
    r_sim = client.post(
        "/api/v1/simulate",
        json={
            "species_id": "solanum_lycopersicum",
            "condition_id": "tomato_early_blight",
            "initial_health_score": 62.0,
            "initial_alap_pct": 19.5,
            "temperature_c": 27.0,
            "humidity_pct": 85.0,
            "soil_moisture_pct": 60.0,
            "intervention_efficacy_override": 0.85,
            "intervention_start_day": 1,
        },
    )
    assert r_sim.status_code == 200
    assert r_sim.json()["is_simulated_forecast"] is True

    # 6. Multi-Plant Farm Dashboard & Contagion Alerts
    r_plants = client.get("/api/v1/plants")
    assert r_plants.status_code == 200
    p_data = r_plants.json()
    assert p_data["total_plants"] >= 6
    assert p_data["active_contagion_alerts_count"] >= 1

    # 7. Real Recovery Time-Lapse & Follow-up Observation Logging
    r_tl = client.get("/api/v1/plants/plant-tomato-hero-01/timelapse")
    assert r_tl.status_code == 200
    assert r_tl.json()["is_recorded_observation"] is True

    r_obs = client.post(
        "/api/v1/plants/plant-tomato-hero-01/observations",
        json={
            "day_number": 21,
            "intervention_applied": "Continued drip irrigation and organic kelp foliar feed",
        },
    )
    assert r_obs.status_code == 200
    assert r_obs.json()["is_recorded_observation"] is True

    # 8. Custom Species Registration + On-Demand TorchTPU Fine-Tuning
    r_reg_sp = client.post(
        "/api/v1/species/register",
        json={
            "common_name": "Himalayan Cardamom",
            "scientific_name": "Amomum subulatum",
            "family": "Zingiberaceae",
            "agricultural_category": "Spice & Agroforestry Crop",
            "trigger_tpu_head_finetune": True,
        },
    )
    assert r_reg_sp.status_code == 200
    assert r_reg_sp.json()["tpu_continual_adaptation"]["status"] == "fine_tuned_and_registered"

    # 9. Conversational & Multilingual Botanical RAG Assistant
    r_chat = client.post(
        "/api/v1/assistant/chat",
        json={
            "query": "How do I prune tomato early blight leaves safely and prevent spread to potatoes?",
            "species_id_or_name": "solanum_lycopersicum",
            "condition_id": "tomato_early_blight",
            "language": "en",
            "expertise_level": "expert",
        },
    )
    assert r_chat.status_code == 200
    assert "answer_markdown" in r_chat.json()
    assert len(r_chat.json()["recommended_video_guides"]) >= 1

    # 10. Google Cloud TPU Sprint & LiteRT Benchmarks Observatory
    r_bench = client.get("/api/v1/tpu/benchmarks")
    assert r_bench.status_code == 200
    b_json = r_bench.json()
    assert "hardware_comparison_table" in b_json
    assert "hybrid_cascade_economics" in b_json
    assert "training_benchmarks" in b_json
    assert "litert_edge_bundle" in b_json
    assert b_json["hybrid_cascade_economics"]["cloud_cost_saved_vs_pure_cloud_tpu_pct"] >= 70.0

    # 11. Multi-Frame Plant Video Upload & Tracking (`POST /api/v1/analyze/video`)
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tmp_vid = tf.name
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_vid, fourcc, 10.0, (224, 224))
        for frame_i in range(20):
            sev = 0.25 + (frame_i % 5) * 0.04
            sample = synthesize_plant_leaf_sample(species_idx=0, disease_idx=1, severity=sev, seed=500 + frame_i)
            writer.write(cv2.cvtColor(sample["image_rgb"], cv2.COLOR_RGB2BGR))
        writer.release()

        with open(tmp_vid, "rb") as vf:
            vid_bytes = vf.read()
    finally:
        if os.path.exists(tmp_vid):
            os.remove(tmp_vid)

    r_vid = client.post(
        "/api/v1/analyze/video",
        files={"file": ("field_tomato_scan.mp4", vid_bytes, "video/mp4")},
        data={"user_species_hint": "Tomato", "inference_mode": "hybrid_cascade"},
    )
    assert r_vid.status_code == 200
    v_json = r_vid.json()
    assert v_json["video_tracking"] is not None
    assert v_json["video_tracking"]["is_video_analysis"] is True
    assert v_json["video_tracking"]["frames_analyzed"] >= 4
    assert len(v_json["video_tracking"]["tracked_keyframes"]) == v_json["video_tracking"]["frames_analyzed"]
    assert any(k["is_best_hero_frame"] for k in v_json["video_tracking"]["tracked_keyframes"])
    assert v_json["leaf_biometrics"]["overlay_base64_png"].startswith("data:image/png;base64,")
    v_med = v_json["medication_and_treatment_guide"]
    assert v_med["necrotic_box_label"]
    assert v_med["chlorotic_box_label"]
    assert len(v_med["medications"]) >= 2
    assert len(v_med["step_by_step_visual_process"]) >= 4
