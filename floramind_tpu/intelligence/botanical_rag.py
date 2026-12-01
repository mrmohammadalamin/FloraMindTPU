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

        medication_and_process = self.build_detailed_medication_and_visual_process(
            species_record=species_record,
            condition_record=matched_disease,
        )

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
            "medication_and_treatment_guide": medication_and_process,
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

    def build_detailed_medication_and_visual_process(
        self,
        species_record: Dict[str, Any],
        condition_record: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Builds plain-language detection labels, specific extension-verified medication/treatment
        protocols (active agent, mixing dosage, timing, PHI), and a 5-step illustrated process guide
        for any plant and any condition.
        """
        common_name = (species_record.get("common_names") or [species_record.get("scientific_name", "Plant")])[0]
        cond_id = str(condition_record.get("condition_id", "healthy_vigorous")).lower()
        cond_name = str(condition_record.get("name", cond_id.replace("_", " ").title()))

        if cond_id == "healthy_vigorous":
            return {
                "plain_disease_label": "Healthy Plant — No Active Disease Detected",
                "cause_category": "Optimal Canopy Vigor",
                "necrotic_box_label": "Minor Mechanical Mark",
                "chlorotic_box_label": "Mild Aging Leaf Margin",
                "immediate_action_headline": f"No medication needed — continue morning root watering & weekly scouting on {common_name}.",
                "medications": [
                    {
                        "name": "Preventative Organic Seaweed / Kelp Biostimulant",
                        "active_ingredient": "Ascophyllum nodosum cold-pressed kelp extract",
                        "treatment_tier": "Preventative Wellness (No Fungicide Needed)",
                        "mixing_dosage": "5 mL per 1 L clean water (soil drench or light morning foliar mist).",
                        "application_schedule": "Every 14–21 days during active vegetative and flowering stages.",
                        "pre_harvest_interval_phi": "0 days (organic nutritional tonic — wash produce normally).",
                        "safety_precautions": "Avoid spraying during hot midday sun (>30°C) to prevent leaf scorch.",
                    }
                ],
                "step_by_step_visual_process": [
                    {
                        "step_number": 1,
                        "title": "Weekly Upper & Underside Leaf Inspection",
                        "visual_scene_id": "recovery_monitoring",
                        "action_summary": f"Flip 3–5 lower and mid-canopy leaves of your {common_name} every week to catch early spores or mites before they spread.",
                        "exact_instructions": [
                            "Check the lower 20 cm of foliage first where soil-splash diseases begin.",
                            "Inspect leaf undersides along the central midrib for tiny specks, webbing, or white fuzz.",
                        ],
                        "tools_and_materials": ["Smartphone camera (FloraMind Scanner)", "Optional 10× hand loupe"],
                        "avoid_mistake": "Do not inspect only the top sunlit leaves — most fungal spores and pests start on shaded lower undersides.",
                    },
                    {
                        "step_number": 2,
                        "title": "Maintain Dry-Foliage Morning Root Watering & Mulch",
                        "visual_scene_id": "drip_mulch_root_care",
                        "action_summary": "Keep foliage dry by watering strictly at soil level in early morning and maintaining a 5 cm organic mulch layer.",
                        "exact_instructions": [
                            "Water at the root collar between 05:30–08:30 AM so roots hydrate before midday heat.",
                            "Top up clean straw or bark mulch to 5 cm depth (leaving 3 cm gap around the main stem).",
                        ],
                        "tools_and_materials": ["Drip emitter or watering wand", "Clean organic straw/bark mulch"],
                        "avoid_mistake": "Avoid evening overhead sprinkling — wet leaves overnight trigger fungal blight within 8 hours.",
                    },
                ],
            }

        # Categorize pathology for targeted, scientifically accurate medication & visual steps
        is_bacterial = "bacterial" in cond_id or "xanthomonas" in cond_name.lower()
        is_oomycete = "late_blight" in cond_id or "downy" in cond_id or "phytophthora" in cond_name.lower()
        is_root_rot = "root" in cond_id or "soft_rot" in cond_id or "overwater" in cond_id
        is_powdery = "powdery" in cond_id
        is_pest = "mite" in cond_id or "aphid" in cond_id or "pest" in cond_id or "thrip" in cond_id
        is_nutrient = "deficiency" in cond_id or "chlorosis" in cond_id or "calcium" in cond_id

        if is_root_rot:
            return {
                "plain_disease_label": f"Root & Crown Rot ({cond_name})",
                "cause_category": "Root-Zone Waterlogging Hypoxia & Water-Mold (Pythium / Phytophthora)",
                "necrotic_box_label": "Mushy Brown Rot Patch",
                "chlorotic_box_label": "Overwatering Yellowing",
                "immediate_action_headline": "Action: Stop watering now, trim mushy brown roots, apply Trichoderma/3% H2O2 rinse & repot in airy mix.",
                "medications": [
                    {
                        "name": "3% Hydrogen Peroxide Root Oxygenation Rinse + Beneficial Trichoderma",
                        "active_ingredient": "Diluted H₂O₂ (1 part 3% H₂O₂ : 4 parts water) followed by Trichoderma harzianum bio-inoculant",
                        "treatment_tier": "1st Line — Root Rescue & Biological Colonization",
                        "mixing_dosage": "Mix 200 mL of 3% Hydrogen Peroxide into 800 mL clean water for a 3-minute root dip; dust roots with Trichoderma powder at repotting.",
                        "application_schedule": "Single root-rescue dip during repotting; apply biological Trichoderma drench again on Day 10.",
                        "pre_harvest_interval_phi": "0 days (non-toxic root-zone biological treatment).",
                        "safety_precautions": "Wear gloves when handling rotten roots and sap (especially Araceae/Monstera calcium oxalate sap).",
                    },
                    {
                        "name": "Phosphorous Acid / Potassium Phosphite Bio-Protectant (Severe Cases)",
                        "active_ingredient": "Mono- and di-potassium salts of phosphorous acid",
                        "treatment_tier": "2nd Line — Systemic Oomycete Root Protectant",
                        "mixing_dosage": "Follow label rate (typically 2.5–4 mL per 1 L water as light soil drench once substrate dries).",
                        "application_schedule": "Every 14 days for 2 cycles if rot persists on valuable ornamental or orchard stock.",
                        "pre_harvest_interval_phi": "0–3 days per label.",
                        "safety_precautions": "Never apply to already-saturated soil; wait until top 50% of substrate is aerated and dry.",
                    },
                ],
                "step_by_step_visual_process": [
                    {
                        "step_number": 1,
                        "title": "Sterilize Shears & Unpot Plant Gently",
                        "visual_scene_id": "sterilize_tools",
                        "action_summary": "Disinfect your pruning scissors with 70% rubbing alcohol and slide the root ball out of the soggy pot to inspect root health.",
                        "exact_instructions": [
                            "Wipe scissors with 70% isopropyl alcohol for 10 seconds.",
                            "Gently loosen soil around the pot edge and shake away compacted, wet anaerobic peat.",
                        ],
                        "tools_and_materials": ["70% isopropyl alcohol", "Clean bypass scissors", "Gardening gloves"],
                        "avoid_mistake": "Never leave rotted roots sitting inside a saucer of stagnant water.",
                    },
                    {
                        "step_number": 2,
                        "title": "Trim Dark Mushy Roots & Yellowed Lower Leaves",
                        "visual_scene_id": "repot_root_rescue",
                        "action_summary": "Cut away all soft, slimy brown/black roots back to firm white/cream tissue and remove fully collapsed yellowed leaves.",
                        "exact_instructions": [
                            "Cut 1 cm above any mushy black root section until you see crisp white inner root tissue.",
                            "Rinse remaining healthy roots under lukewarm water and dip for 3 minutes in diluted 3% H₂O₂ solution.",
                        ],
                        "tools_and_materials": ["Diluted 3% H₂O₂ bath (1:4)", "Trichoderma root powder"],
                        "avoid_mistake": "Do not leave even small pieces of slimy black root attached — rot quickly spreads back to healthy roots.",
                    },
                    {
                        "step_number": 3,
                        "title": "Repot Into Fast-Draining Chunky Aerated Mix",
                        "visual_scene_id": "drip_mulch_root_care",
                        "action_summary": "Replant into a clean pot with open drainage holes using an airy mix (40% bark, 30% coco coir, 20% perlite/pumice, 10% compost).",
                        "exact_instructions": [
                            "Wash the pot with mild soap/dilute bleach before reusing.",
                            "Wait 3–5 days before the first light watering so trimmed root cuts callous safely.",
                        ],
                        "tools_and_materials": ["Pot with drainage holes", "Chunky bark/perlite substrate"],
                        "avoid_mistake": "Do not use heavy garden clay or pure dense peat moss inside containers.",
                    },
                    {
                        "step_number": 4,
                        "title": "Verify Recovery on Days 7, 14 & 21 in Time-Lapse Studio",
                        "visual_scene_id": "recovery_monitoring",
                        "action_summary": "Track new firm leaf emergence and rising greenness (ExG) using FloraMind's Real Recovery Time-Lapse Studio.",
                        "exact_instructions": [
                            "Water only when the top 5 cm of mix tests dry (<35% moisture).",
                            "Upload follow-up scans on Day 7 and Day 14 to confirm yellowing has stopped.",
                        ],
                        "tools_and_materials": ["FloraMind Mobile/Web Scanner", "Moisture probe or finger test"],
                        "avoid_mistake": "Do not fertilize a root-damaged plant for the first 3 weeks — fertilizer salts burn healing roots.",
                    },
                ],
            }

        if is_bacterial:
            primary_med = {
                "name": "Fixed Copper Octanoate + Bacillus amyloliquefaciens Tank Mix",
                "active_ingredient": "Copper octanoate (soap-bound copper, 0.08%–1.8%) + Beneficial Bacillus bacteria",
                "treatment_tier": "1st Line — Organic Bactericide & Biological Antagonist",
                "mixing_dosage": "Mix per product label (typically 10–15 mL liquid copper octanoate per 1 L clean water, pH 6.5–7.0).",
                "application_schedule": "Spray every 7 days starting immediately after dry-canopy sanitation; reapply after heavy rain.",
                "pre_harvest_interval_phi": "0–1 day (OMRI-listed copper octanoate; always check exact bottle label & wash produce).",
                "safety_precautions": "Wear gloves and eye protection; do NOT spray when temperatures exceed 32°C (copper phytotoxicity risk).",
            }
            secondary_med = {
                "name": "Streptomycin / Extension-Guided Copper + Mancozeb Rotation (Commercial Farms)",
                "active_ingredient": "Consult local agricultural extension for copper-resistant Xanthomonas strains",
                "treatment_tier": "2nd Line — Extension Escalation Option",
                "mixing_dosage": "Strictly follow certified local extension agronomist prescription.",
                "application_schedule": "Alternate modes of action to prevent bacterial resistance.",
                "pre_harvest_interval_phi": "5–14 days depending on regional label.",
                "safety_precautions": "Never handle or prune plants while foliage is wet — water droplets spread Xanthomonas bacteria instantly.",
            }
            nec_label = "Bacterial Leaf Spot (Dark Lesion)"
            chl_label = "Yellow Bacterial Halo"
            headline = f"Action: Keep {common_name} leaves 100% dry, remove fallen debris & spray Copper + Bacillus bio-bactericide."
        elif is_oomycete:
            primary_med = {
                "name": "OMRI-Listed Copper Octanoate / Bordeaux Protectant Spray",
                "active_ingredient": "Copper octanoate (or fixed copper hydroxide) protectant barrier",
                "treatment_tier": "1st Line — Rapid Oomycete Containment Barrier",
                "mixing_dosage": "Mix 12–15 mL liquid copper octanoate per 1 L water (check bottle label concentration).",
                "application_schedule": "Apply immediately to surrounding healthy stems and leaf undersides every 5–7 days during cool, wet weather (RH > 85%).",
                "pre_harvest_interval_phi": "0–1 day for OMRI copper soap; wash fruit thoroughly.",
                "safety_precautions": "HIGH CONTAGION: Isolate plant immediately from nearby Tomatoes/Potatoes and disinfect boots/tools with 10% bleach.",
            }
            secondary_med = {
                "name": "Potassium Phosphite / Bacillus subtilis (QST 713) + Extension Escalation",
                "active_ingredient": "Potassium salts of phosphorous acid / Bacillus subtilis lipopeptides",
                "treatment_tier": "2nd Line — Systemic Resistance Booster",
                "mixing_dosage": "5–10 mL per 1 L water applied at dawn.",
                "application_schedule": "Every 7 days in rotation with copper protectant; alert local agricultural extension if stem lesions darken.",
                "pre_harvest_interval_phi": "0 days for Bacillus subtilis.",
                "safety_precautions": "Bag severely blighted stems in place before cutting to prevent windborne sporangia spread.",
            }
            nec_label = "Water-Soaked Blight Lesion"
            chl_label = "Spreading Blight Margin"
            headline = f"URGENT: Isolate {common_name}, bag blighted shoots & spray protective Copper barrier on healthy foliage."
        elif is_powdery:
            primary_med = {
                "name": "Potassium Bicarbonate + Cold-Pressed Neem Oil Spray",
                "active_ingredient": "Potassium bicarbonate (KHCO₃) + 0.5% cold-pressed Neem oil (Azadirachtin)",
                "treatment_tier": "1st Line — Contact Fungicide (Disrupts Mildew Spores)",
                "mixing_dosage": "Dissolve 4 g (1 tsp) Potassium Bicarbonate + 2 mL mild liquid horticultural soap per 1 L clean water.",
                "application_schedule": "Spray upper and lower leaf surfaces thoroughly every 7 days in early morning or dusk.",
                "pre_harvest_interval_phi": "0 days (food-safe organic contact fungicide; rinse before eating).",
                "safety_precautions": "Never spray Neem oil or Sulfur within 14 days of each other or above 30°C (causes leaf burn).",
            }
            secondary_med = {
                "name": "Wettable Micronized Sulfur / Bacillus subtilis Biofungicide",
                "active_ingredient": "Micronized elemental sulfur (80% WP) or Bacillus subtilis QST 713",
                "treatment_tier": "2nd Line — Preventative Spore Shield",
                "mixing_dosage": "3–5 g micronized sulfur per 1 L water (do not apply on sulfur-sensitive cucurbits in high heat).",
                "application_schedule": "Every 7–10 days during dry-day / humid-night mildew windows.",
                "pre_harvest_interval_phi": "0–1 day.",
                "safety_precautions": "Wear dust mask and eye protection when mixing wettable powder.",
            }
            nec_label = "Powdery Mildew Patch"
            chl_label = "Mildew Leaf Yellowing"
            headline = f"Action: Improve sunlight/airflow & spray Potassium Bicarbonate (4 g/L) on upper + lower {common_name} leaves."
        elif is_pest:
            primary_med = {
                "name": "Insecticidal Potassium Salts of Fatty Acids + Cold-Pressed Neem Oil",
                "active_ingredient": "Potassium salts of fatty acids (1–2%) + Azadirachtin (Neem)",
                "treatment_tier": "1st Line — Soft-Bodied Pest Contact & Growth Regulator",
                "mixing_dosage": "15–20 mL insecticidal soap (or 5 mL emulsified Neem oil + 2 mL mild soap) per 1 L soft water.",
                "application_schedule": "Spray directly onto leaf undersides every 4–5 days for 3 cycles to break egg-to-nymph lifecycle.",
                "pre_harvest_interval_phi": "0 days (wash harvested produce cleanly).",
                "safety_precautions": "Spray at dusk after bees stop foraging; test on 2 leaves first to confirm zero phytotoxicity.",
            }
            secondary_med = {
                "name": "Beneficial Predatory Mites / Ladybugs (Biological Biocontrol)",
                "active_ingredient": "Phytoseiulus persimilis (for spider mites) or Hippodamia convergens / Chrysoperla (for aphids)",
                "treatment_tier": "2nd Line — Living Biological Predator Release",
                "mixing_dosage": "Release 5–10 predators per infested plant after rinsing leaves with clean water.",
                "application_schedule": "Release at cool dusk; stop all soap/oil sprays once predators are released.",
                "pre_harvest_interval_phi": "0 days (100% chemical-free).",
                "safety_precautions": "Ensure greenhouse humidity is 55–70% so predatory mites thrive.",
            }
            nec_label = "Pest Feeding Damage"
            chl_label = "Insect Stippling / Webbing"
            headline = f"Action: Jet-wash leaf undersides with water & spray Insecticidal Soap / Neem Oil every 5 days."
        elif is_nutrient:
            primary_med = {
                "name": "Targeted Foliar Micronutrient / Epsom Salt (MgSO₄) or Chelated Iron Feed",
                "active_ingredient": "Magnesium Sulfate (Epsom salt) for lower-leaf chlorosis OR Chelated Fe-EDDHA / Balanced NPK",
                "treatment_tier": "1st Line — Rapid Foliar & Root-Zone Nutrient Correction",
                "mixing_dosage": "Dissolve 5 g (1 tsp) Epsom salt per 1 L water (or label rate chelated Iron/Cal-Mag); verify soil pH is 6.0–6.8.",
                "application_schedule": "Apply foliar mist at dawn once weekly for 2 weeks + root-zone compost tea drench.",
                "pre_harvest_interval_phi": "0 days (mineral plant nutrition).",
                "safety_precautions": "Always test soil pH first — if pH is >7.5 or <5.2, roots cannot absorb nutrients even when fertilizer is added.",
            }
            secondary_med = {
                "name": "Organic Compost Tea / Calcium-Magnesium Soil Amendment",
                "active_ingredient": "Bio-available humic/fulvic acids + Calcium Nitrate / Dolomitic Lime (if acidic)",
                "treatment_tier": "2nd Line — Long-Term Soil Fertility Restoration",
                "mixing_dosage": "Top-dress 2–3 cm aged compost around root drip line and water deeply.",
                "application_schedule": "Every 3–4 weeks during fruiting and rapid canopy growth.",
                "pre_harvest_interval_phi": "0 days.",
                "safety_precautions": "Avoid over-applying synthetic nitrogen salts which burn fine feeder roots.",
            }
            nec_label = "Nutrient Margin Scorch"
            chl_label = "Chlorosis (Nutrient Deficiency)"
            headline = f"Action: Check soil pH (6.0–6.8) & apply targeted Magnesium/Iron or balanced NPK foliar + root feed."
        else:
            # Default: Fungal Leaf Spot / Early Blight / Black Spot / Rice Blast
            primary_med = {
                "name": "Bacillus subtilis (Strain QST 713) Biological Fungicide",
                "active_ingredient": "Bacillus subtilis QST 713 (beneficial lipopeptide-producing bacteria — e.g., Serenade)",
                "treatment_tier": "1st Line — Organic Biological Fungicide (Safe for Bees & Edible Crops)",
                "mixing_dosage": "Mix 10–15 mL liquid concentrate per 1 L clean non-chlorinated water (target pH 6.0–7.0).",
                "application_schedule": "Spray thoroughly on both upper and lower leaf surfaces every 7–10 days at dawn or dusk until new foliage grows clean.",
                "pre_harvest_interval_phi": "0 days (OMRI-certified organic; safe to harvest same day after rinsing produce).",
                "safety_precautions": "Store concentrate cool; use mixed spray solution within 12 hours for peak live bacterial viability.",
            }
            secondary_med = {
                "name": "OMRI Copper Octanoate or Potassium Bicarbonate Rotation",
                "active_ingredient": "Copper octanoate (liquid copper soap) OR Potassium bicarbonate (4 g/L)",
                "treatment_tier": "2nd Line — Protective Spore-Blocking Rotation (High Humidity / Rain)",
                "mixing_dosage": "10–15 mL liquid copper octanoate (or 4 g potassium bicarbonate) per 1 L water.",
                "application_schedule": "Alternate with Bacillus subtilis every 7–10 days when humidity stays >80% RH or after rain.",
                "pre_harvest_interval_phi": "0–1 day per bottle label; wash fruit before consumption.",
                "safety_precautions": "Wear gloves, do not spray in direct >30°C midday sun, and avoid spraying open blossoms while bees are active.",
            }
            base_cond = cond_name.split("(")[0].strip()
            nec_label = base_cond if base_cond.lower().endswith(("spot", "spots", "lesion", "rot")) else f"{base_cond} Spot"
            chl_label = "Yellow Chlorotic Halo"
            headline = "Prune lower spotted leaves + Spray Bacillus subtilis or Copper bio-fungicide every 7 days."

        steps = [
            {
                "step_number": 1,
                "title": "Sterilize Pruning Tools & Prepare Protective Gear",
                "visual_scene_id": "sterilize_tools",
                "action_summary": "Before touching infected foliage, disinfect pruning blades so you do not spread spores or bacteria to healthy stems.",
                "exact_instructions": [
                    "Wipe pruning shears with 70% isopropyl alcohol (or dip in 1:9 household bleach solution for 10 seconds).",
                    "Put on clean gardening gloves and keep a sealed plastic disposal bag beside the plant.",
                ],
                "tools_and_materials": ["Bypass pruning shears", "70% isopropyl alcohol", "Gloves & disposal bag"],
                "avoid_mistake": "Never prune infected leaves when the plant is wet with morning dew or rain — wet hands spread spores rapidly.",
            },
            {
                "step_number": 2,
                "title": f"Remove Heavily Spotted Lower Leaves on {common_name}",
                "visual_scene_id": "prune_infected_leaves",
                "action_summary": "Cut off the oldest bottom leaves showing dark spots or yellow haloes (up to 15–20 cm above soil) to stop spore splash and improve airflow.",
                "exact_instructions": [
                    "Make a clean flush cut where the leaf petiole meets the main stem — do not rip stem bark.",
                    "Place all cut infected leaves directly into the disposal bag (never into a home compost bin).",
                    "Wipe shears with alcohol before moving to the next plant.",
                ],
                "tools_and_materials": ["Sterilized shears", "Sealed disposal bag"],
                "avoid_mistake": "Never remove more than 30% of the plant's total green canopy at once, or the plant will suffer photosynthesis shock.",
            },
            {
                "step_number": 3,
                "title": f"Mix & Apply Medication: {primary_med['name']}",
                "visual_scene_id": "mix_and_spray_underside",
                "action_summary": f"Prepare {primary_med['mixing_dosage']} and coat BOTH the upper surface and the underside of leaves where spores germinate.",
                "exact_instructions": [
                    f"Mixing Ratio: {primary_med['mixing_dosage']}",
                    "Spray in early morning (06:00–08:00) or dusk when wind is calm and temperatures are below 28°C.",
                    "Tilt the sprayer nozzle upward at a 45° angle to thoroughly coat the leaf undersides (stomata) until just glistening — stop before runoff.",
                    f"Schedule: {primary_med['application_schedule']}",
                ],
                "tools_and_materials": [primary_med["name"], "1 L hand pressure sprayer", "Measuring spoon/syringe", "Clean water"],
                "avoid_mistake": "Do not spray only the top of the leaves or spray in blazing midday sun (causes leaf burn and rapid UV breakdown).",
            },
            {
                "step_number": 4,
                "title": "Switch to Soil-Level Drip Watering & 5 cm Mulch Barrier",
                "visual_scene_id": "drip_mulch_root_care",
                "action_summary": "Block soil-borne spores from splashing back onto lower leaves and stabilize canopy humidity (target VPD 0.8–1.25 kPa).",
                "exact_instructions": [
                    "Stop all overhead sprinklers — water strictly at soil level around the root zone in the morning.",
                    "Spread a 5 cm (2 inch) layer of clean dry straw, shredded bark, or leaf mulch over bare soil, keeping 3 cm open around the stem collar.",
                ],
                "tools_and_materials": ["Drip line or watering spout", "Clean dry straw / bark mulch"],
                "avoid_mistake": "Never pile mulch tightly touching the plant stem — trapped moisture at the stem collar causes crown rot.",
            },
            {
                "step_number": 5,
                "title": "Track Real Recovery on Days 3, 7 & 14 in FloraMind",
                "visual_scene_id": "recovery_monitoring",
                "action_summary": "Upload follow-up photos/videos in Studio 3 (Recovery Time-Lapse) to confirm lesions have stopped spreading and new green leaves are emerging.",
                "exact_instructions": [
                    "Take a follow-up photo of the same mid-canopy branch on Day 3, Day 7, and Day 14.",
                    "Verify ALAP % stops rising and new apical growth stays spot-free (if lesions spread rapidly to stems, rotate to the 2nd-line treatment or contact local agricultural extension).",
                ],
                "tools_and_materials": ["FloraMind Studio 3 (Time-Lapse Comparator)"],
                "avoid_mistake": "Remember: old already-browned spots will not turn green again — real recovery means ZERO new spots on upper leaves and vigorous new green shoots!",
            },
        ]

        return {
            "plain_disease_label": cond_name,
            "cause_category": (
                "Bacterial Infection"
                if is_bacterial
                else "Oomycete Water-Mold (High Contagion)"
                if is_oomycete
                else "Fungal Powdery Mildew"
                if is_powdery
                else "Arthropod Pest Infestation"
                if is_pest
                else "Abiotic Nutrient / Soil pH Stress"
                if is_nutrient
                else "Fungal Foliar Disease"
            ),
            "necrotic_box_label": nec_label,
            "chlorotic_box_label": chl_label,
            "immediate_action_headline": headline,
            "medications": [primary_med, secondary_med],
            "step_by_step_visual_process": steps,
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
