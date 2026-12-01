"""
Pydantic v2 Data Contracts for the FloraMind TPU FastAPI Intelligence Gateway.
Covers all 13 Core Features from floramindtpu.docx + 7 Smart TPU & Cloud AI Features.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MicroclimateInput(BaseModel):
    temperature_c: float = Field(default=26.5, ge=-20.0, le=60.0, description="Ambient air temperature (°C)")
    humidity_pct: float = Field(default=82.0, ge=0.0, le=100.0, description="Relative humidity (%)")
    rainfall_mm_24h: float = Field(default=4.5, ge=0.0, le=500.0, description="24-hour rainfall or overhead irrigation (mm)")
    leaf_wetness_hours: float = Field(default=8.0, ge=0.0, le=24.0, description="Estimated daily leaf wetness duration (hours)")
    soil_moisture_pct: Optional[float] = Field(default=58.0, ge=0.0, le=100.0, description="Optional IoT soil moisture (%)")
    soil_ph: Optional[float] = Field(default=6.4, ge=3.0, le=9.5, description="Optional soil pH")
    soil_ec_ds_m: Optional[float] = Field(default=1.6, ge=0.0, le=15.0, description="Optional soil electrical conductivity (dS/m)")
    cultivation_environment: str = Field(
        default="outdoor_field",
        description="Growing environment: outdoor_field, greenhouse, indoor_container, hydroponic, orchard",
    )


class AnalyzePlantRequest(BaseModel):
    preset_sample_id: Optional[str] = Field(
        default=None,
        description="Optional demo preset ID (e.g. 'tomato_early_blight', 'tomato_late_blight', 'chilli_bacterial_spot', 'rice_blast', 'monstera_root_rot', 'rose_black_spot', 'healthy_tomato')",
    )
    image_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded photograph or extracted video frame (data URL or raw base64)",
    )
    video_frames_base64: Optional[List[str]] = Field(
        default=None,
        description="Optional list of client-extracted base64 keyframes from a plant video for multi-frame tracking",
    )
    video_filename: Optional[str] = Field(
        default=None,
        description="Optional filename of the uploaded plant video",
    )
    user_species_hint: Optional[str] = Field(
        default=None,
        description="Optional user-provided plant common/scientific name for universal any-plant grounding",
    )
    plant_profile_id: Optional[str] = Field(
        default=None,
        description="Optional tracked plant ID to append observation to",
    )
    inference_mode: str = Field(
        default="hybrid_cascade",
        description="'cloud_tpu_teacher', 'edge_litert_student', or 'hybrid_cascade' (auto confidence-gated edge->cloud)",
    )
    strip_exif_gps: bool = Field(default=True, description="Scrub EXIF GPS coordinates for farmer privacy")
    microclimate: MicroclimateInput = Field(default_factory=MicroclimateInput)


class CounterfactualSimulationRequest(BaseModel):
    species_id: str = Field(default="solanum_lycopersicum")
    condition_id: str = Field(default="tomato_early_blight")
    initial_health_score: float = Field(default=64.0, ge=0.0, le=100.0)
    initial_alap_pct: float = Field(default=18.5, ge=0.0, le=100.0)
    temperature_c: float = Field(default=26.5, ge=-10.0, le=55.0)
    humidity_pct: float = Field(default=82.0, ge=5.0, le=100.0)
    soil_moisture_pct: float = Field(default=58.0, ge=0.0, le=100.0)
    intervention_efficacy_override: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Custom intervention effectiveness (0.0=none, 1.0=maximum IPM adherence)"
    )
    intervention_start_day: int = Field(default=1, ge=1, le=14, description="Day treatment is started (shows cost of delayed action)")


class RegisterPlantProfileRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120, description="User label, e.g., 'Greenhouse Row 2 - Heirloom Tomato #4'")
    species_id_or_name: str = Field(..., min_length=1, max_length=120, description="Any plant species or common name")
    location_zone: str = Field(default="Zone A - Main Garden", max_length=120)
    cultivation_mode: str = Field(default="outdoor_field")
    initial_condition_id: str = Field(default="healthy_vigorous")
    initial_health_score: float = Field(default=88.0, ge=0.0, le=100.0)
    initial_alap_pct: float = Field(default=2.0, ge=0.0, le=100.0)
    notes: str = Field(default="")


class RecordFollowUpObservationRequest(BaseModel):
    day_number: int = Field(..., ge=1, le=365)
    intervention_applied: str = Field(
        default="Pruned lower affected leaves, switched to morning drip irrigation, applied Bacillus subtilis biofungicide"
    )
    preset_recovery_stage: Optional[int] = Field(
        default=None, description="Optional stage index (0..3) from demo recovery sequence"
    )
    image_base64: Optional[str] = Field(default=None)
    temperature_c: float = Field(default=24.0)
    humidity_pct: float = Field(default=65.0)


class RegisterCustomSpeciesRequest(BaseModel):
    common_name: str = Field(..., min_length=2, max_length=100)
    scientific_name: str = Field(..., min_length=2, max_length=120)
    family: str = Field(default="General Vascular Plant")
    agricultural_category: str = Field(default="Custom Farm / Garden Crop")
    soil_and_sunlight: str = Field(default="Well-drained fertile loam, pH 6.0-6.8, full sun to partial shade.")
    watering_guidance: str = Field(default="Consistent base watering; avoid prolonged leaf wetness.")
    key_symptoms_to_watch: str = Field(default="Leaf spots, chlorosis, wilting, and sap-sucking pests.")
    human_and_pet_safety: str = Field(default="Verify botanical identity with local extension before culinary/fodder use.")
    trigger_tpu_head_finetune: bool = Field(
        default=True, description="Immediately run on-demand TorchTPU continual head adaptation for this new species"
    )


class ConversationalAssistantRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    species_id_or_name: Optional[str] = Field(default="solanum_lycopersicum")
    condition_id: Optional[str] = Field(default="tomato_early_blight")
    language: str = Field(default="en", description="Language code: en, es, hi, bn, fr, ar, ja")
    expertise_level: str = Field(default="beginner", description="'beginner' or 'expert'")


class TriggerTPUBenchmarkRequest(BaseModel):
    epochs: int = Field(default=2, ge=1, le=10)
    batch_size: int = Field(default=16, ge=4, le=128)
    run_distillation: bool = Field(default=True)
    run_litert_export: bool = Field(default=True)
