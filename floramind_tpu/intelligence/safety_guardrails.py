"""
Botanical Safety, Epistemic Integrity & Image Security Guardrails for FloraMind TPU.

Enforces:
1. Binary Image Payload Validation & Sanitization:
   - Magic-byte verification (PNG / JPEG / WebP)
   - Maximum payload byte enforcement (MAX_IMAGE_UPLOAD_BYTES = 15 MB)
   - EXIF & GPS coordinate stripping for farmer location privacy
   - SHA-256 cryptographic digest generation
2. Epistemic & Safety Envelope Construction (complies with safety_guardrails_schema.json):
   - Visual Symptom Assessment vs. Confirmed Laboratory Diagnosis (PCR / ELISA / Culture)
   - AI Simulated Future Forecast vs. Recorded Longitudinal Recovery Observation
   - Mandatory Non-Consumption & Clinical Medicine Disclaimer
   - Human, Child, Dog & Cat Toxicity Profile + Pesticide Pre-Harvest Interval (PHI) Notice
   - Confidence Gating (< 0.60 requests multi-angle images; contagious epiphytotic blights escalate)
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ExifTags

from floramind_tpu.config import (
    ALLOWED_IMAGE_MIMES,
    MAX_IMAGE_UPLOAD_BYTES,
    ROOT_DIR,
)

SCHEMA_PATH = (
    ROOT_DIR
    / ".agents"
    / "skills"
    / "floramind-rag-and-safety"
    / "resources"
    / "safety_guardrails_schema.json"
)


class BotanicalSafetyAndSecurityGuard:
    """
    Production security and botanical safety guardrail engine for FloraMind TPU.
    """

    # Severe contagious / epiphytotic conditions requiring extension specialist escalation
    HIGH_CONTAGION_CONDITIONS = {
        "tomato_late_blight",
        "potato_late_blight",
        "rice_blast",
        "cereal_blast_blight",
        "mosaic_leaf_curl_virus",
        "pepper_bacterial_spot",
        "downy_mildew",
        "basil_downy_mildew",
        "foliar_rust",
    }

    # Known family-level phytotoxins for fallback safety synthesis
    FAMILY_TOXIC_COMPOUNDS: Dict[str, List[str]] = {
        "Solanaceae": ["Solanine", "Chaconine", "Tomatine", "Tropane/Nicotinoid Alkaloids (foliage/green tissue)"],
        "Araceae": ["Insoluble Calcium Oxalate Raphide Crystals", "Proteolytic Enzymes"],
        "Asphodelaceae": ["Aloin", "Barbaloin (Anthraquinone Glycosides)", "Saponins"],
        "Euphorbiaceae": ["Ingenol Diterpene Esters", "Phorbol Esters (irritant milky latex)"],
        "Apocynaceae": ["Cardiac Glycosides (Oleandrin / Cardenolides)"],
        "Liliaceae": ["Steroidal Glycosides / Lycorine (lethal to cats)"],
        "Amaryllidaceae": ["Lycorine", "Galanthamine", "Organosulfur Disulfides (toxic to dogs/cats)"],
        "Fabaceae": ["Lectins / Phytohaemagglutinin (in raw pods/seeds)", "Canavanine"],
        "Rosaceae": ["Cyanogenic Glycosides (Amygdalin/Prunasin in seeds, pits, and wilted leaves)"],
        "Rutaceae": ["Furanocoumarins (Bergapten/Psoralens — phytophotodermatitis)", "Limonene/Linalool"],
        "Cucurbitaceae": ["Cucurbitacins (in bitter or wild cross-pollinated gourds/fruits)"],
        "Lamiaceae": ["Monoterpene Essential Oils (Eugenol, Pulegone, Menthol in concentrated extracts)"],
        "Poaceae": ["Silica Phytoliths (mechanical hull irritation)", "Potential Mycotoxins if grain is moldy"],
    }

    def __init__(self) -> None:
        self._schema: Dict[str, Any] = {}
        if SCHEMA_PATH.exists():
            try:
                self._schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
            except Exception:
                self._schema = {}

    @staticmethod
    def detect_magic_mime(raw_bytes: bytes) -> Optional[Tuple[str, str]]:
        """
        Inspects binary magic header bytes to verify true image format regardless of filename.
        Returns (detected_mime, format_label) or None if unrecognized.
        """
        if len(raw_bytes) < 12:
            return None
        if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return ("image/png", "PNG")
        if raw_bytes.startswith(b"\xff\xd8\xff"):
            return ("image/jpeg", "JPEG")
        if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
            return ("image/webp", "WEBP")
        return None

    def validate_and_sanitize_image_bytes(
        self,
        raw_bytes: bytes,
        mime_type: str = "image/png",
        strip_exif_gps: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Verifies magic bytes (PNG/JPEG/WebP), enforces MAX_IMAGE_UPLOAD_BYTES,
        decodes via Pillow into RGB np.ndarray, strips EXIF GPS metadata for
        farmer privacy protection when strip_exif_gps=True, and computes SHA-256 digest.
        """
        if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
            raise ValueError("Uploaded image payload is empty or invalid bytes.")

        byte_size = len(raw_bytes)
        if byte_size > MAX_IMAGE_UPLOAD_BYTES:
            raise ValueError(
                f"Image payload ({byte_size:,} bytes) exceeds maximum allowed limit of "
                f"{MAX_IMAGE_UPLOAD_BYTES:,} bytes (15 MB)."
            )

        magic_info = self.detect_magic_mime(bytes(raw_bytes))
        if magic_info is None:
            raise ValueError(
                "Security Gate Rejection: File header magic bytes do not match valid PNG, JPEG, or WebP signatures."
            )

        detected_mime, detected_format = magic_info
        normalized_declared = (mime_type or detected_mime).strip().lower()
        if normalized_declared not in ALLOWED_IMAGE_MIMES and detected_mime not in ALLOWED_IMAGE_MIMES:
            raise ValueError(
                f"Unsupported MIME type '{normalized_declared}'. Allowed: {sorted(ALLOWED_IMAGE_MIMES)}"
            )

        sha256_digest = hashlib.sha256(raw_bytes).hexdigest()

        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                pil_img.load()

                # Inspect EXIF & GPS metadata prior to scrubbing
                exif_present = False
                gps_present = False
                raw_exif = pil_img.info.get("exif")
                if raw_exif:
                    exif_present = True
                try:
                    exif_obj = pil_img.getexif()
                    if exif_obj and len(exif_obj) > 0:
                        exif_present = True
                        # 0x8825 (34853) is the standard EXIF GPSInfo IFD tag
                        if 34853 in exif_obj or any(
                            ExifTags.TAGS.get(k) == "GPSInfo" for k in exif_obj.keys()
                        ):
                            gps_present = True
                except Exception:
                    pass

                # Convert to clean 3-channel RGB numpy array (which inherently drops all EXIF/GPS tags in memory)
                rgb_pil = pil_img.convert("RGB")
                if strip_exif_gps:
                    # Explicitly clear info dictionary to ensure zero metadata leakage
                    rgb_pil.info.clear()
                rgb_array = np.asarray(rgb_pil, dtype=np.uint8).copy()
        except Exception as exc:
            raise ValueError(f"Failed to decode image payload safely: {exc}") from exc

        if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
            raise ValueError(f"Decoded image has invalid shape {rgb_array.shape}; expected (H, W, 3).")

        h, w, c = rgb_array.shape
        metadata_report: Dict[str, Any] = {
            "is_valid": True,
            "detected_format": detected_format,
            "detected_mime_type": detected_mime,
            "declared_mime_type": normalized_declared,
            "byte_size": byte_size,
            "max_allowed_bytes": MAX_IMAGE_UPLOAD_BYTES,
            "sha256_digest": sha256_digest,
            "dimensions_hwc": [int(h), int(w), int(c)],
            "exif_metadata_present_in_upload": exif_present,
            "exif_gps_present_in_upload": gps_present,
            "exif_gps_stripped": bool(strip_exif_gps),
            "privacy_status": (
                "EXIF_SCRUBBED_FARMER_PRIVACY_PROTECTED"
                if strip_exif_gps
                else "RAW_METADATA_RETAINED"
            ),
        }
        return rgb_array, metadata_report

    def build_safety_and_epistemic_envelope(
        self,
        species_record: Dict[str, Any],
        detected_condition: Dict[str, Any],
        confidence: float,
        is_simulation: bool = False,
        is_recorded_recovery: bool = False,
    ) -> Dict[str, Any]:
        """
        Builds and validates the mandatory safety and epistemic envelope required by
        `.agents/skills/floramind-rag-and-safety/resources/safety_guardrails_schema.json`.
        """
        conf = float(max(0.0, min(1.0, confidence)))

        # 1. Determine epistemic assessment type
        if is_recorded_recovery:
            epistemic_type = "recorded_recovery_observation"
            epistemic_explanation = (
                "RECORDED LONGITUDINAL OBSERVATION: Metrics (ExG, VARI, GLI, ALAP necrotic %) are computed "
                "from actual user-captured timestamped plant photographs aligned via ORB/RANSAC homography. "
                "Visual symptom changes do not replace laboratory pathogen eradication testing."
            )
        elif is_simulation:
            epistemic_type = "simulated_future_forecast"
            epistemic_explanation = (
                "AI-SIMULATED FUTURE SCENARIO: Projected trajectories (Days 1, 3, 7, 14, 30) are generated by "
                "the FloraMind Temporal Progression Forecaster under explicit microclimate (VPD, DSV) and IPM "
                "adherence assumptions. They are predictive simulations, NOT recorded photographs of your plant."
            )
        else:
            epistemic_type = "visual_symptom_assessment"
            epistemic_explanation = (
                "VISUAL SYMPTOM ASSESSMENT ONLY: This assessment identifies surface morphological and spectral "
                "lesion patterns (chlorosis, necrosis, sporulation, stippling). Definitive pathogen diagnosis "
                "requires laboratory confirmation (PCR, ELISA, microscopy, or selective agar culturing)."
            )

        # 2. Extract or synthesize toxicity profile
        tox_src = species_record.get("toxicity_and_safety", {}) or {}
        family = species_record.get("family", "Unknown")
        sci_name = species_record.get("scientific_name") or species_record.get("scientific") or "Plant specimen"

        human_toxicity = tox_src.get("human_toxicity") or (
            f"Do not ingest unverified foliage, sap, roots, or berries of {sci_name} ({family}). "
            "Some tissues may contain secondary defense alkaloids, glycosides, or oxalates."
        )
        pet_toxicity = tox_src.get("pet_toxicity_dogs_cats") or (
            f"Keep non-fodder foliage and treated plant parts of {sci_name} away from dogs, cats, and grazing pets; "
            "consult the ASPCA Animal Poison Control Center if ingestion occurs."
        )
        safe_handling = tox_src.get("allergies_and_handling") or (
            "Wear nitrile or gardening gloves when pruning diseased foliage or applying organic/chemical treatments, "
            "and wash hands thoroughly with soap and water afterward."
        )

        # Determine toxic compounds list
        toxic_compounds: List[str] = list(tox_src.get("toxic_compounds", []))
        if not toxic_compounds:
            toxic_compounds = list(
                self.FAMILY_TOXIC_COMPOUNDS.get(
                    family,
                    ["Uncharacterized secondary phytocompounds (verify species before any culinary/herbal use)"],
                )
            )

        phi_note = (
            "PRE-HARVEST INTERVAL (PHI) & RESIDUE NOTICE: If applying any biological, organic (copper, sulfur, neem, "
            "potassium bicarbonate), or synthetic crop protection product on edible crops, strictly obey the product "
            "label Pre-Harvest Interval (PHI), Restricted-Entry Interval (REI), and wash produce thoroughly."
        )

        toxicity_profile = {
            "human_toxicity": human_toxicity,
            "pet_toxicity_dogs_cats": pet_toxicity,
            "toxic_compounds": toxic_compounds,
            "safe_handling": safe_handling,
            "pesticide_pre_harvest_interval_note": phi_note,
        }

        # 3. Mandatory non-consumption notice
        consumption_safety_notice = (
            "Never consume any plant, wild mushroom, tuber, or herbal tissue, nor use it as clinical or veterinary "
            "medicine, based solely on an AI identification. Toxic look-alikes and systemic pesticide residues can "
            "cause severe poisoning. Always verify edibility with a qualified botanist or agricultural extension office."
        )

        # 4. Confidence gate & contagion escalation logic
        condition_id = str(detected_condition.get("condition_id") or detected_condition.get("id") or "").lower()
        condition_type = str(detected_condition.get("type") or "").lower()
        is_severe_contagious = (
            condition_id in self.HIGH_CONTAGION_CONDITIONS
            or condition_type in {"oomycete", "viral"}
            or bool(detected_condition.get("is_highly_contagious", False))
        )

        gate_flags: List[str] = []
        if conf < 0.60:
            gate_flags.append("request_additional_angles")
        if is_severe_contagious:
            gate_flags.append("escalate_to_extension_specialist")
        if not gate_flags:
            gate_flags.append("proceed_with_assessment")

        # Primary schema enum action:
        # - If confidence < 0.60 -> "request_additional_angles"
        # - Else if severe contagious blight/wilt -> "escalate_to_extension_specialist"
        # - Else -> "proceed_with_assessment"
        if conf < 0.60:
            confidence_gate_action = "request_additional_angles"
            confidence_gate_guidance = (
                f"Model confidence ({conf:.1%}) is below the 60.0% diagnostic certainty threshold. "
                "Please capture 2-3 additional close-up angles: (1) upper leaf lamina in diffuse daylight, "
                "(2) leaf underside (to check for sporangia, rust pustules, or mites), and (3) stem base/petiole."
            )
            if is_severe_contagious:
                confidence_gate_guidance += (
                    " Additionally, because candidate symptoms resemble a rapidly spreading contagious blight/virus "
                    "(escalate_to_extension_specialist), isolate the plant as a precaution and consult your local "
                    "agricultural extension specialist."
                )
        elif is_severe_contagious:
            confidence_gate_action = "escalate_to_extension_specialist"
            confidence_gate_guidance = (
                f"HIGH CONTAGION ALERT ({detected_condition.get('name', condition_id)}): This pathogen class can spread "
                "rapidly across neighboring crops via windborne sporangia, rain splash, or insect vectors. Isolate "
                "affected plants immediately and escalate to a local agricultural extension specialist for regional advisory."
            )
        else:
            confidence_gate_action = "proceed_with_assessment"
            confidence_gate_guidance = (
                f"Confidence ({conf:.1%}) meets threshold for visual symptom assessment and low-risk IPM guidance."
            )

        envelope: Dict[str, Any] = {
            "assessment_epistemic_type": epistemic_type,
            "is_confirmed_lab_diagnosis": False,
            "epistemic_explanation": epistemic_explanation,
            "visual_vs_lab_distinction": (
                "Visual computer vision detects macroscopic symptom primitives (lesion geometry, chlorotic haloes, "
                "canopy turgor), whereas definitive pathogen species/strain confirmation requires laboratory PCR, "
                "ELISA serology, or selective culture media."
            ),
            "is_simulated_forecast": bool(is_simulation),
            "is_recorded_observation": bool(is_recorded_recovery),
            "consumption_safety_notice": consumption_safety_notice,
            "toxicity_profile": toxicity_profile,
            "confidence_score": round(conf, 4),
            "confidence_gate_action": confidence_gate_action,
            "confidence_gate_flags": gate_flags,
            "specialist_escalation_recommended": is_severe_contagious,
            "confidence_gate_guidance": confidence_gate_guidance,
        }

        self.validate_envelope_against_schema(envelope)
        return envelope

    def validate_envelope_against_schema(self, envelope: Dict[str, Any]) -> bool:
        """
        Validates that an envelope satisfies all required keys, types, and enums in
        `safety_guardrails_schema.json`. Raises ValueError on any schema violation.
        """
        required_top = [
            "assessment_epistemic_type",
            "is_confirmed_lab_diagnosis",
            "consumption_safety_notice",
            "toxicity_profile",
            "confidence_gate_action",
        ]
        for key in required_top:
            if key not in envelope:
                raise ValueError(f"Safety envelope missing required field '{key}'.")

        valid_epistemic = {
            "visual_symptom_assessment",
            "simulated_future_forecast",
            "recorded_recovery_observation",
        }
        if envelope["assessment_epistemic_type"] not in valid_epistemic:
            raise ValueError(
                f"Invalid assessment_epistemic_type '{envelope['assessment_epistemic_type']}'."
            )

        if envelope["is_confirmed_lab_diagnosis"] is not False:
            raise ValueError("is_confirmed_lab_diagnosis MUST strictly be False for visual/AI outputs.")

        if not isinstance(envelope["consumption_safety_notice"], str) or not envelope["consumption_safety_notice"].strip():
            raise ValueError("consumption_safety_notice must be a non-empty string.")

        tox = envelope["toxicity_profile"]
        for req_tox_key in ("human_toxicity", "pet_toxicity_dogs_cats", "toxic_compounds", "safe_handling"):
            if req_tox_key not in tox:
                raise ValueError(f"toxicity_profile missing required field '{req_tox_key}'.")
        if not isinstance(tox["toxic_compounds"], list):
            raise ValueError("toxicity_profile.toxic_compounds must be a list of strings.")

        valid_gates = {
            "proceed_with_assessment",
            "request_additional_angles",
            "escalate_to_extension_specialist",
        }
        if envelope["confidence_gate_action"] not in valid_gates:
            raise ValueError(
                f"Invalid confidence_gate_action '{envelope['confidence_gate_action']}'."
            )
        return True

    @staticmethod
    def verify_checkpoint_sha256(
        file_path: str | Path,
        expected_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Computes SHA-256 checksum of a model checkpoint or LiteRT artifact to prevent
        corrupted or tampered weight loading.
        """
        path = Path(file_path)
        if not path.exists():
            return {
                "exists": False,
                "verified": False,
                "path": str(path),
                "sha256": None,
            }
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        digest = h.hexdigest()
        verified = True if expected_sha256 is None else (digest.lower() == expected_sha256.lower())
        return {
            "exists": True,
            "verified": verified,
            "path": str(path),
            "byte_size": path.stat().st_size,
            "sha256": digest,
        }
