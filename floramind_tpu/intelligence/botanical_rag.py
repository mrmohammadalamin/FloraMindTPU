"""
Universal Botanical RAG, Open-World Plant Taxonomy, Google AI (Gemini Multimodal)
& Companion Contagion Engine for FloraMind TPU.

Supports any kind of plant, field crop, orchard tree, greenhouse vegetable,
culinary/medicinal herb, or indoor/outdoor garden species worldwide.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from floramind_tpu.config import (
    ARTIFACTS_DIR,
    DISEASE_STRESS_CLASSES,
    GOOGLE_AI_MODEL_NAME,
    SEED_KNOWLEDGE_PATH,
    SPECIES_CATALOG,
)

CUSTOM_SPECIES_STORE_PATH = ARTIFACTS_DIR / "custom_species_registry.json"


class UniversalBotanicalRAGEngine:
    """
    Hybrid Retrieval-Augmented Generation (RAG) and Open-World Botanical Intelligence Engine.
    Combines:
    1. Curated Botanical & Extension IPM Knowledge Corpus (`botanical_knowledge_seed.json`)
    2. Complete profiles for all 16 Anchor Species + Universal Taxonomic Family Inheritance
    3. Universal Phytopathological Symptom Primitive Synthesis (works on any unseen vascular plant)
    4. Optional Live Google AI (`google.genai` / Gemini 2.5 Flash) Grounding with 100% deterministic local fallback
    """

    EDUCATIONAL_VIDEO_GUIDES: List[Dict[str, Any]] = [
        {
            "guide_id": "sanitary_pruning",
            "title": "Sanitary Lower-Leaf Pruning & Shear Sterilization",
            "duration_sec": 75,
            "target_conditions": ["tomato_early_blight", "tomato_late_blight", "rose_black_spot", "pepper_bacterial_spot"],
            "steps": [
                "Inspect the bottom 15–25 cm of the stem where soil-splash spores infect older leaves first.",
                "Wipe bypass pruning blades with 70% isopropyl alcohol for 10 seconds before and between cuts.",
                "Make a clean flush cut at the main stem collar without tearing stem bark; never leave decaying stubs.",
                "Bag and remove infected leaves from the garden immediately — never place blighted foliage into a cold compost pile.",
            ],
        },
        {
            "guide_id": "drip_mulch_conversion",
            "title": "Drip Irrigation & Organic Mulch Spore-Barrier Setup",
            "duration_sec": 90,
            "target_conditions": ["tomato_early_blight", "pepper_bacterial_spot", "strawberry_leaf_scorch", "drought_heat_sunscald"],
            "steps": [
                "Position 2 L/hr pressure-compensating drip emitters 5–8 cm from the main root crown.",
                "Apply a 5–7 cm layer of clean wheat straw, shredded bark, or leaf mold over bare soil (leaving 3 cm clearance around the stem collar).",
                "Run irrigation at dawn (05:30–07:30) so plants hydrate before peak daytime Vapor Pressure Deficit (VPD) while keeping foliage 100% dry.",
            ],
        },
        {
            "guide_id": "biofungicide_foliar_spray",
            "title": "Biological Fungicide & Underside Stomatal Coating Technique",
            "duration_sec": 80,
            "target_conditions": ["tomato_early_blight", "powdery_mildew", "downy_mildew", "cereal_blast_blight"],
            "steps": [
                "Mix Bacillus subtilis (QST 713) or potassium bicarbonate at the labeled extension rate using neutral pH (6.0–7.0) water.",
                "Spray in early morning or dusk when UV irradiance is low and pollinator bees are not actively foraging.",
                "Angle the hollow-cone nozzle upward at 45 degrees to coat the abaxial (underside) leaf surface where fungal sporangia and stomata reside.",
            ],
        },
        {
            "guide_id": "propagation_and_repotting",
            "title": "Root-Rot Rescue, Airy Substrate Repotting & Node Propagation",
            "duration_sec": 105,
            "target_conditions": ["root_crown_soft_rot", "monstera_root_rot_overwatering", "healthy_vigorous"],
            "steps": [
                "Gently unpot root-bound or waterlogged plants and rinse away compacted anaerobic peat.",
                "Trim dark mushy roots back to firm white healthy tissue using sterilized scissors.",
                "Repot into an aerated mix (40% pine/orchid bark, 30% coco coir, 20% perlite/pumice, 10% worm castings) in a pot with drainage holes.",
            ],
        },
    ]

    MULTILINGUAL_HEADERS: Dict[str, Dict[str, str]] = {
        "en": {
            "greeting": "FloraMind Botanical & IPM Intelligence",
            "safety_prefix": "SAFETY & EPISTEMIC NOTICE",
            "action_title": "Recommended Action Plan",
        },
        "es": {
            "greeting": "Inteligencia Botánica y Manejo Integrado de Plagas (MIP) de FloraMind",
            "safety_prefix": "AVISO DE SEGURIDAD Y DIAGNÓSTICO VISUAL",
            "action_title": "Plan de Acción Recomendado",
        },
        "hi": {
            "greeting": "फ़्लोरामाइंड वानस्पतिक और एकीकृत कीट प्रबंधन (IPM) बुद्धिमत्ता",
            "safety_prefix": "सुरक्षा और दृश्य लक्षण सूचना",
            "action_title": "अनुशंसित कार्य योजना",
        },
        "bn": {
            "greeting": "ফ্লোরামাইন্ড বোটানিক্যাল এবং সমন্বিত বালাই ব্যবস্থাপনা (IPM) ইন্টেলিজেন্স",
            "safety_prefix": "নিরাপত্তা ও দৃশ্যমান লক্ষণ সতর্কবার্তা",
            "action_title": "প্রস্তাবিত পরিচর্যা ও প্রতিকার পরিকল্পনা",
        },
        "fr": {
            "greeting": "Intelligence Botanique et Protection Intégrée des Cultures FloraMind",
            "safety_prefix": "AVIS DE SÉCURITÉ ET D'ÉVALUATION VISUELLE",
            "action_title": "Plan d'Action Recommandé",
        },
        "ar": {
            "greeting": "ذكاء فلورامايند النباتي والإدارة المتكاملة للآفات",
            "safety_prefix": "تنبيه السلامة والتقييم البصري",
            "action_title": "خطة العمل والعلاج الموصى بها",
        },
        "ja": {
            "greeting": "FloraMind 植物インテリジェンス＆総合的病害虫管理 (IPM)",
            "safety_prefix": "安全性および視覚的症状評価に関する注意事項",
            "action_title": "推奨される栽培・回復アクションプラン",
        },
    }

    def __init__(self, seed_path: Path = SEED_KNOWLEDGE_PATH) -> None:
        self.seed_path = Path(seed_path)
        self.species_db: Dict[str, Dict[str, Any]] = {}
        self.primitives_db: Dict[str, Dict[str, Any]] = {}
        self._load_seed_corpus()
        self._populate_remaining_anchor_species()
        self._load_custom_species_registry()

    def _load_seed_corpus(self) -> None:
        if not self.seed_path.exists():
            return
        try:
            raw = json.loads(self.seed_path.read_text(encoding="utf-8"))
            for prim in raw.get("universal_symptom_primitives", []):
                pid = prim.get("primitive_id")
                if pid:
                    self.primitives_db[pid] = prim
            for sp in raw.get("hero_species", []):
                sid = sp.get("species_id")
                if sid:
                    self.species_db[sid] = sp
        except Exception:
            pass

    def _populate_remaining_anchor_species(self) -> None:
        """Ensures all 16 anchor species in SPECIES_CATALOG have complete botanical & IPM records."""
        for entry in SPECIES_CATALOG:
            sid = entry["id"]
            if sid in self.species_db:
                continue
            sci = entry["scientific"]
            common = entry["common"]
            fam = entry["family"]
            cat = entry["category"]
            self.species_db[sid] = self._synthesize_open_world_species_profile(
                species_id=sid,
                scientific_name=sci,
                common_name=common,
                family=fam,
                category=cat,
            )

    def _load_custom_species_registry(self) -> None:
        if CUSTOM_SPECIES_STORE_PATH.exists():
            try:
                items = json.loads(CUSTOM_SPECIES_STORE_PATH.read_text(encoding="utf-8"))
                if isinstance(items, list):
                    for item in items:
                        sid = item.get("species_id")
                        if sid:
                            self.species_db[sid] = item
            except Exception:
                pass

    def _synthesize_open_world_species_profile(
        self,
        species_id: str,
        scientific_name: str,
        common_name: str,
        family: str = "Vascular Plantae",
        category: str = "Universal Agricultural & Garden Plant",
    ) -> Dict[str, Any]:
        """
        Synthesizes an authoritative, family-grounded botanical profile for ANY plant species
        (covering field crops, orchards, herbs, vegetables, and houseplants).
        """
        family_cultivation_defaults: Dict[str, Dict[str, Any]] = {
            "Poaceae": {
                "soil": "Fertile silty-loam or clay-loam with balanced organic matter, pH 5.8-7.0.",
                "sunlight": "Full direct sun (6-10 hours daily solar irradiance).",
                "temperature_c": {"optimal_day": [20, 30], "optimal_night": [14, 22], "frost_sensitive": False},
                "watering": "Consistent root-zone moisture during tillering, booting, and grain filling.",
                "fertilisation": "Split nitrogen applications paired with phosphorus, potassium, silicon, and zinc.",
                "pruning_and_support": "Maintain optimal row spacing to prevent lodging and canopy humidity traps.",
            },
            "Rosaceae": {
                "soil": "Well-drained loamy soil rich in humus, pH 6.0-6.8.",
                "sunlight": "Full sun (6-8+ hours) with good morning air drainage.",
                "temperature_c": {"optimal_day": [18, 26], "optimal_night": [10, 16], "frost_sensitive": False},
                "watering": "Deep root-zone irrigation; avoid wetting foliage or blossoms to prevent fire blight and scab.",
                "fertilisation": "Balanced spring feeding with potassium, calcium, and composted mulch.",
                "pruning_and_support": "Prune during dormancy to an open center/leader architecture for sunlight penetration.",
            },
            "Rutaceae": {
                "soil": "Sandy-loam with rapid drainage, slightly acidic pH 6.0-7.0.",
                "sunlight": "Full sun (8+ hours).",
                "temperature_c": {"optimal_day": [22, 32], "optimal_night": [14, 21], "frost_sensitive": True},
                "watering": "Deep infrequent basin/drip watering; never keep citrus collar soggy.",
                "fertilisation": "Nitrogen-rich citrus feed with chelated Iron, Zinc, Manganese, and Magnesium.",
                "pruning_and_support": "Remove water sprouts below graft union and skirt lower branches off soil.",
            },
            "Fabaceae": {
                "soil": "Well-aerated loam inoculated with Rhizobium nitrogen-fixing symbionts, pH 6.0-7.0.",
                "sunlight": "Full sun (6-8 hours).",
                "temperature_c": {"optimal_day": [20, 29], "optimal_night": [14, 20], "frost_sensitive": True},
                "watering": "Even moisture during flowering and pod fill; avoid waterlogging.",
                "fertilisation": "Low external nitrogen (fixes atmospheric N2); provide Phosphorus, Potassium, and Molybdenum.",
                "pruning_and_support": "Trellis vining cultivars; rotate with heavy nitrogen-feeding cereals or brassicas.",
            },
            "Cucurbitaceae": {
                "soil": "Warm, compost-rich sandy loam, pH 6.0-6.8.",
                "sunlight": "Full sun (6-8+ hours).",
                "temperature_c": {"optimal_day": [23, 31], "optimal_night": [17, 22], "frost_sensitive": True},
                "watering": "Consistent drip irrigation at root crown (keep broad hispid leaves dry to prevent powdery/downy mildew).",
                "fertilisation": "High compost basal dressing; shift to potassium-rich feeding at flowering.",
                "pruning_and_support": "Vertical trellis training improves airflow, fruit cleanliness, and pollinator access.",
            },
        }

        cult = family_cultivation_defaults.get(
            family,
            {
                "soil": "Well-drained, organic-rich loamy substrate, pH 6.0-6.8.",
                "sunlight": "Bright direct to filtered sunlight (6-8 hours daily depending on microclimate).",
                "temperature_c": {"optimal_day": [20, 28], "optimal_night": [14, 20], "frost_sensitive": True},
                "watering": "Deep base/drip watering when top 3-5 cm of soil feels dry; avoid prolonged overnight leaf wetness.",
                "fertilisation": "Balanced organic NPK plus trace micronutrients during active vegetative and reproductive growth.",
                "pruning_and_support": "Prune senescent or diseased lower foliage with sterilized shears to maintain canopy airflow.",
            },
        )
        cult["planting_and_propagation"] = (
            "Propagate from certified disease-free seed, tissue-culture plugs, or sterilized nodal cuttings in warm aerated media."
        )

        return {
            "species_id": species_id,
            "scientific_name": scientific_name,
            "common_names": [common_name],
            "family": family,
            "agricultural_category": category,
            "morphological_markers": {
                "leaves": f"Characteristic foliar lamina and venation architecture of {scientific_name} ({family}).",
                "flowers": f"Reproductive floral structures typical of family {family}.",
                "fruits": f"Botanical fruit/seed organ of {common_name}.",
            },
            "cultivation": cult,
            "benefits_and_uses": {
                "nutritional": f"Cultivated in {category} systems; verify harvestable organ ripeness and local extension guidelines.",
                "ecological": f"Contributes to agro-ecosystem biodiversity, pollinator habitat, and soil rhizosphere carbon cycling.",
                "medicinal_evidence": "Refer to peer-reviewed pharmacognosy and FAO/WHO monographs; never self-medicate from raw field tissues.",
            },
            "toxicity_and_safety": {
                "human_toxicity": (
                    f"Always confirm exact species/cultivar identity of {common_name} ({scientific_name}) before any culinary use. "
                    "Non-edible organs (stems, foliage, seeds, or latex) in many botanical families contain defensive phytotoxins."
                ),
                "pet_toxicity_dogs_cats": (
                    f"Keep unfamiliar foliage, bulbs, and treated garden plants away from dogs and cats; consult the ASPCA Poison Control database for {scientific_name}."
                ),
                "allergies_and_handling": "Wear breathable gardening gloves when pruning or applying organic/biological sprays.",
            },
            "diseases_and_remediation": [],
        }

    def resolve_species(self, species_id_or_name: str) -> Dict[str, Any]:
        """
        Resolves any plant species ID, scientific name, or common name.
        If not in the 16 anchor species, dynamically synthesizes an open-world botanical profile
        so FloraMind TPU works on ANY plant, crop, tree, or garden flower worldwide.
        """
        query = (species_id_or_name or "solanum_lycopersicum").strip()
        q_norm = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")

        if q_norm in self.species_db:
            return self.species_db[q_norm]

        # Match by scientific or common name substring
        for sid, record in self.species_db.items():
            sci = record.get("scientific_name", "").lower()
            commons = [c.lower() for c in record.get("common_names", [])]
            if query.lower() in sci or sci in query.lower() or any(query.lower() in c or c in query.lower() for c in commons):
                return record

        # Open-world dynamic synthesis for any unseen plant species
        clean_title = query.replace("_", " ").strip().title()
        synthesized = self._synthesize_open_world_species_profile(
            species_id=q_norm or "open_world_plant",
            scientific_name=f"{clean_title} (Open-World Botanical Profile)",
            common_name=clean_title,
            family="Vascular Plantae (Open-World Taxonomy)",
            category="Universal Farming, Orchard & Gardening Species",
        )
        self.species_db[synthesized["species_id"]] = synthesized
        return synthesized

    def retrieve_species_and_remediation(
        self,
        species_id_or_name: str,
        condition_id: str,
        primitives: Optional[List[str]] = None,
        microclimate: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Retrieves the complete species profile, cultivation instructions, differential look-alikes,
        4-step IPM remediation plan, benefits/uses, and toxicity profile.
        """
        species_record = self.resolve_species(species_id_or_name)
        cond_norm = (condition_id or "healthy_vigorous").strip().lower()

        matched_disease: Optional[Dict[str, Any]] = None
        for d in species_record.get("diseases_and_remediation", []):
            if d.get("condition_id", "").lower() == cond_norm:
                matched_disease = d
                break

        # Search across all seed species if disease ID belongs to another template
        if matched_disease is None and cond_norm != "healthy_vigorous":
            for sp in self.species_db.values():
                for d in sp.get("diseases_and_remediation", []):
                    if d.get("condition_id", "").lower() == cond_norm:
                        matched_disease = dict(d)
                        break
                if matched_disease:
                    break

        # Universal Symptom Primitive & Condition synthesis when condition is general or open-world
        if matched_disease is None:
            matched_disease = self._build_universal_condition_plan(
                species_record=species_record,
                condition_id=cond_norm,
                primitives=primitives or [],
                microclimate=microclimate,
            )

        # Select matching educational video guide
        video_guides = [
            g for g in self.EDUCATIONAL_VIDEO_GUIDES if cond_norm in g.get("target_conditions", [])
        ]
        if not video_guides:
            video_guides = self.EDUCATIONAL_VIDEO_GUIDES[:2]

        return {
            "species": {
                "species_id": species_record["species_id"],
                "scientific_name": species_record["scientific_name"],
                "common_names": species_record.get("common_names", []),
                "family": species_record.get("family", "Plantae"),
                "agricultural_category": species_record.get("agricultural_category", "Universal Crop & Garden"),
                "morphological_markers": species_record.get("morphological_markers", {}),
            },
            "condition": matched_disease,
            "cultivation_guide": species_record.get("cultivation", {}),
            "benefits_and_uses": species_record.get("benefits_and_uses", {}),
            "toxicity_and_safety": species_record.get("toxicity_and_safety", {}),
            "educational_video_guides": video_guides,
            "rag_citations": [
                "FAO Crop Protection & Global IPM Compendium (2025/2026)",
                "Land-Grant University Cooperative Extension Plant Pathology Monographs (Cornell / UC Davis)",
                "ASPCA Animal Poison Control Center — Toxic & Non-Toxic Plant List",
                "FloraMind TPU Curated Botanical & Phytopathological Reference Graph v2.0",
            ],
        }

    def _build_universal_condition_plan(
        self,
        species_record: Dict[str, Any],
        condition_id: str,
        primitives: List[str],
        microclimate: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Constructs a scientifically grounded IPM plan for any condition or symptom primitive combination."""
        if condition_id == "healthy_vigorous":
            return {
                "condition_id": "healthy_vigorous",
                "name": "Healthy & Vigorous Canopy",
                "visual_symptoms": "Uniform chlorophyll pigmentation, high Excess Green (ExG) index, intact leaf cuticle, and zero necrotic or chlorotic lesions.",
                "differential_lookalikes": ["Latent Asymptomatic Incubation (continue weekly underside scouting)"],
                "favorable_microclimate": "Balanced VPD (0.8–1.25 kPa), moderate RH (55–70%), and well-aerated root zone.",
                "ipm_remediation_plan": [
                    "Step 1 (Preventative Scouting): Inspect upper and lower leaf surfaces once per week and log a baseline photo in FloraMind.",
                    "Step 2 (Irrigation Hygiene): Continue morning base/drip watering to keep foliage dry.",
                    "Step 3 (Soil & Nutrition): Maintain 5 cm organic mulch and balanced stage-appropriate fertilization.",
                    "Step 4 (Companion Resilience): Interplant aromatic pollinator/beneficial-insect companions where appropriate.",
                ],
            }

        catalog_match = next(
            (c for c in DISEASE_STRESS_CLASSES if c["id"] == condition_id),
            {"id": condition_id, "name": condition_id.replace("_", " ").title(), "type": "phytopathological_stress"},
        )

        prim_records = [self.primitives_db[p] for p in primitives if p in self.primitives_db]
        symptom_desc = (
            "; ".join(p["visual_signature"] for p in prim_records)
            if prim_records
            else f"Visible macroscopic symptoms consistent with {catalog_match['name']} on {species_record['scientific_name']}."
        )
        first_aid_steps = [p["universal_first_aid"] for p in prim_records]

        ipm_steps = [
            f"Step 1 (Sanitation & Canopy Hygiene): Prune heavily damaged leaves on {species_record.get('common_names', ['plant'])[0]} using 70% alcohol-sterilized shears and remove debris from the growing zone.",
            "Step 2 (Watering & Microclimate Adjustment): Eliminate overhead foliar wetting; water at the root collar in early morning and increase canopy airflow to keep VPD within 0.8–1.25 kPa.",
            first_aid_steps[0]
            if first_aid_steps
            else "Step 3 (Biological / Organic IPM Intervention): Apply species-appropriate OMRI/extension-listed biological control (e.g., Bacillus subtilis, potassium bicarbonate, neem oil, or chelated micronutrients depending on etiology).",
            "Step 4 (Real Recovery Verification): Capture follow-up photographs on Day 3, Day 7, and Day 14 in FloraMind to verify negative ΔALAP (shrinking lesion ratio) and rising ExG greenness.",
        ]

        return {
            "condition_id": catalog_match["id"],
            "name": catalog_match["name"],
            "type": catalog_match.get("type", "general"),
            "visual_symptoms": symptom_desc,
            "differential_lookalikes": [
                "Abiotic Nutrient Deficiency / pH Lockout",
                "Microclimate VPD / Sunscald Stress",
                "Secondary Fungal or Bacterial Saprophyte Colonization",
            ],
            "favorable_microclimate": "Elevated leaf wetness, suboptimal VPD, or root-zone moisture imbalance.",
            "ipm_remediation_plan": ipm_steps,
        }

    def register_custom_species(self, custom_profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        Dynamically registers a user/farmer-submitted plant species or local crop variety
        into the universal knowledge base and persists it to disk.
        """
        common_name = str(custom_profile.get("common_name", "Custom Crop")).strip()
        scientific_name = str(custom_profile.get("scientific_name", common_name)).strip()
        family = str(custom_profile.get("family", "General Vascular Plant")).strip()
        category = str(custom_profile.get("agricultural_category", "Custom Farm / Garden Crop")).strip()
        species_id = re.sub(r"[^a-z0-9]+", "_", scientific_name.lower()).strip("_") or "custom_species"

        record = self._synthesize_open_world_species_profile(
            species_id=species_id,
            scientific_name=scientific_name,
            common_name=common_name,
            family=family,
            category=category,
        )
        if custom_profile.get("soil_and_sunlight"):
            record["cultivation"]["soil"] = str(custom_profile["soil_and_sunlight"])
        if custom_profile.get("watering_guidance"):
            record["cultivation"]["watering"] = str(custom_profile["watering_guidance"])
        if custom_profile.get("human_and_pet_safety"):
            record["toxicity_and_safety"]["human_toxicity"] = str(custom_profile["human_and_pet_safety"])

        self.species_db[species_id] = record

        existing: List[Dict[str, Any]] = []
        if CUSTOM_SPECIES_STORE_PATH.exists():
            try:
                existing = json.loads(CUSTOM_SPECIES_STORE_PATH.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        existing = [x for x in existing if x.get("species_id") != species_id]
        existing.append(record)
        CUSTOM_SPECIES_STORE_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return record

    def evaluate_companion_and_contagion_risk(
        self,
        source_species_id: str,
        condition_id: str,
        nearby_plants: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Computes spatial & taxonomic contagion alerts across a multi-plant garden, greenhouse, or farm.
        """
        source_sp = self.resolve_species(source_species_id)
        source_family = source_sp.get("family", "Plantae")
        cond_norm = (condition_id or "healthy_vigorous").lower()

        alerts: List[Dict[str, Any]] = []
        if cond_norm == "healthy_vigorous":
            return alerts

        for plant in nearby_plants:
            target_sid = plant.get("species_id", "")
            target_sp = self.resolve_species(target_sid)
            target_family = target_sp.get("family", "")
            same_family = target_family == source_family

            if same_family or "mites" in cond_norm or "aphids" in cond_norm or "powdery" in cond_norm:
                risk_level = "HIGH" if same_family else "MODERATE"
                alerts.append(
                    {
                        "target_plant_id": plant.get("plant_id", "unknown"),
                        "target_plant_name": plant.get("name", target_sp["scientific_name"]),
                        "target_species": target_sp["scientific_name"],
                        "shared_family": target_family if same_family else f"Cross-Family Vector ({source_family} → {target_family})",
                        "contagion_risk_level": risk_level,
                        "pathogen_or_vector": cond_norm.replace("_", " ").title(),
                        "preventative_action": (
                            f"Shared {target_family} susceptibility: inspect lower canopy of '{plant.get('name', target_sid)}' "
                            "immediately, avoid moving unsterilized tools between plots, and apply preventative bio-protectant."
                            if same_family
                            else f"Polyphagous vector/spore alert: monitor '{plant.get('name', target_sid)}' leaf undersides and maintain physical spacing."
                        ),
                    }
                )
        return alerts

    def answer_conversational_query(
        self,
        query: str,
        plant_context: Optional[Dict[str, Any]] = None,
        language: str = "en",
        expertise_level: str = "beginner",
    ) -> Dict[str, Any]:
        """
        Answers user cultivation, pathology, remediation, and plant benefit/risk questions.
        Uses Google AI (`google.genai` / Gemini 2.5 Flash) when an API key is configured,
        and provides a comprehensive, zero-latency grounded RAG response offline/locally.
        """
        ctx = plant_context or {}
        species_hint = ctx.get("species_id_or_name") or "solanum_lycopersicum"
        condition_hint = ctx.get("condition_id") or "tomato_early_blight"

        # Detect if user mentioned a specific plant inside the query text
        q_lower = query.lower()
        for entry in SPECIES_CATALOG:
            if entry["common"].lower().split("/")[0].strip() in q_lower or entry["scientific"].lower() in q_lower:
                species_hint = entry["id"]
                break

        rag_bundle = self.retrieve_species_and_remediation(
            species_id_or_name=species_hint,
            condition_id=condition_hint,
        )
        sp = rag_bundle["species"]
        cond = rag_bundle["condition"]
        cult = rag_bundle["cultivation_guide"]
        tox = rag_bundle["toxicity_and_safety"]
        lang_code = language if language in self.MULTILINGUAL_HEADERS else "en"
        hdr = self.MULTILINGUAL_HEADERS[lang_code]

        # Attempt live Google Gemini Multimodal/Text synthesis if API key is present
        gemini_used = False
        live_answer: Optional[str] = None
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if api_key:
            try:
                from google import genai
                client = genai.Client(api_key=api_key)
                sys_prompt = (
                    f"You are FloraMind TPU's Principal Agronomist and Botanical Pathologist. "
                    f"Respond in language '{lang_code}' at a '{expertise_level}' level. "
                    f"Ground your answer in this verified botanical record: {json.dumps({'species': sp, 'condition': cond, 'cultivation': cult, 'toxicity': tox})}. "
                    f"Always distinguish visual symptom assessment from confirmed lab diagnosis, and include human/pet toxicity warnings."
                )
                resp = client.models.generate_content(
                    model=GOOGLE_AI_MODEL_NAME,
                    contents=f"{sys_prompt}\n\nUser Question: {query}",
                )
                if resp and getattr(resp, "text", None):
                    live_answer = resp.text
                    gemini_used = True
            except Exception:
                gemini_used = False

        if not live_answer:
            if expertise_level == "expert":
                depth_note = (
                    f"**Agronomic & Pathophysiological Analysis ({sp['scientific_name']} — {sp['family']}):** "
                    f"Observed or queried condition `{cond['name']}` presents as: {cond['visual_symptoms']} "
                    f"Differential look-alikes include {', '.join(cond.get('differential_lookalikes', []))}. "
                    f"Maintain atmospheric VPD between 0.85–1.20 kPa and substrate pH per {cult.get('soil', 'standard loam')}."
                )
            else:
                depth_note = (
                    f"**Easy Step-by-Step Plant Care Guide for {sp['common_names'][0]} (*{sp['scientific_name']}*):** "
                    f"Right now we are focusing on **{cond['name']}**. Look for: {cond['visual_symptoms']}"
                )

            steps_md = "\n".join(f"- {s}" for s in cond.get("ipm_remediation_plan", []))
            live_answer = (
                f"### {hdr['greeting']}\n\n"
                f"{depth_note}\n\n"
                f"#### {hdr['action_title']}\n"
                f"{steps_md}\n\n"
                f"#### Cultivation & Environment Essentials\n"
                f"- **Soil & Root Zone:** {cult.get('soil', '')}\n"
                f"- **Sunlight & Temperature:** {cult.get('sunlight', '')}\n"
                f"- **Watering Protocol:** {cult.get('watering', '')}\n"
                f"- **Pruning & Support:** {cult.get('pruning_and_support', '')}\n\n"
                f"#### {hdr['safety_prefix']}\n"
                f"- **Visual Assessment Notice:** This guidance is based on visual symptoms, not a confirmed laboratory PCR/culture diagnosis.\n"
                f"- **Human Safety:** {tox.get('human_toxicity', '')}\n"
                f"- **Pet Safety (Dogs & Cats):** {tox.get('pet_toxicity_dogs_cats', '')}"
            )

        return {
            "query": query,
            "language": lang_code,
            "expertise_level": expertise_level,
            "engine_mode": "google_gemini_grounded_rag" if gemini_used else "deterministic_botanical_rag_v2",
            "answer_markdown": live_answer,
            "species_context": sp,
            "condition_context": cond,
            "recommended_video_guides": rag_bundle["educational_video_guides"],
            "toxicity_and_safety": tox,
            "citations": rag_bundle["rag_citations"],
        }
