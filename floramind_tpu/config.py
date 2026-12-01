"""
Unified Configuration, Taxonomic Constants, Security Policies & Hardware Settings
for FloraMind TPU.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
LITERT_DIR = ARTIFACTS_DIR / "litert_edge"
BENCHMARKS_DIR = ARTIFACTS_DIR / "benchmarks"
DEMO_MEDIA_DIR = ARTIFACTS_DIR / "demo_media"
DATA_DIR = ARTIFACTS_DIR / "data"
DB_PATH = ARTIFACTS_DIR / "floramind_state.db"
SEED_KNOWLEDGE_PATH = (
    ROOT_DIR / ".agents" / "skills" / "floramind-rag-and-safety" / "resources" / "botanical_knowledge_seed.json"
)

for _d in (ARTIFACTS_DIR, CHECKPOINTS_DIR, LITERT_DIR, BENCHMARKS_DIR, DEMO_MEDIA_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Static shapes enforced for Google Cloud TPU (XLA) zero-recompilation guarantee
STATIC_IMAGE_SIZE: int = 224
STATIC_SEQ_LEN: int = 8
FORECAST_HORIZONS_DAYS: List[int] = [1, 3, 7, 14, 30]
FORECAST_SCENARIOS: List[str] = [
    "untreated",
    "recommended_remediation",
    "optimal_cultivation",
]

# Universal Agricultural & Botanical Domains supported by FloraMind TPU
AGRICULTURAL_DOMAINS: List[str] = [
    "Vegetable & Greenhouse Crop",
    "Cereal & Staple Field Crop",
    "Root & Tuber Field Crop",
    "Fruit & Berry Horticulture",
    "Culinary & Medicinal Herb",
    "Indoor Houseplant & Tropical Ornamental",
    "Ornamental Garden & Cut-Flower Shrub",
    "Succulent, Medicinal & Arid Garden Plant",
    "Legume, Oilseed & Cash Crop",
    "Forestry, Agroforestry & Shade Tree",
]

# Core 16 Multi-Domain Anchor Species trained in Base Classifier + Open-World Extension
SPECIES_CATALOG: List[Dict[str, str]] = [
    {"id": "solanum_lycopersicum", "scientific": "Solanum lycopersicum", "common": "Tomato", "family": "Solanaceae", "category": "Vegetable & Greenhouse Crop"},
    {"id": "capsicum_annuum", "scientific": "Capsicum annuum", "common": "Chilli / Bell Pepper", "family": "Solanaceae", "category": "Vegetable & Spice Crop"},
    {"id": "solanum_tuberosum", "scientific": "Solanum tuberosum", "common": "Potato", "family": "Solanaceae", "category": "Root & Tuber Field Crop"},
    {"id": "oryza_sativa", "scientific": "Oryza sativa", "common": "Rice (Paddy)", "family": "Poaceae", "category": "Cereal & Staple Field Crop"},
    {"id": "zea_mays", "scientific": "Zea mays", "common": "Maize / Corn", "family": "Poaceae", "category": "Cereal & Row Field Crop"},
    {"id": "triticum_aestivum", "scientific": "Triticum aestivum", "common": "Wheat", "family": "Poaceae", "category": "Cereal & Staple Field Crop"},
    {"id": "fragaria_ananassa", "scientific": "Fragaria × ananassa", "common": "Strawberry", "family": "Rosaceae", "category": "Fruit & Berry Horticulture"},
    {"id": "malus_domestica", "scientific": "Malus domestica", "common": "Apple Tree", "family": "Rosaceae", "category": "Fruit & Berry Horticulture"},
    {"id": "citrus_sinensis", "scientific": "Citrus × sinensis", "common": "Sweet Orange / Citrus", "family": "Rutaceae", "category": "Fruit & Berry Horticulture"},
    {"id": "ocimum_basilicum", "scientific": "Ocimum basilicum", "common": "Sweet Basil", "family": "Lamiaceae", "category": "Culinary & Medicinal Herb"},
    {"id": "mentha_spicata", "scientific": "Mentha spicata", "common": "Spearmint / Mint", "family": "Lamiaceae", "category": "Culinary & Medicinal Herb"},
    {"id": "glycine_max", "scientific": "Glycine max", "common": "Soybean", "family": "Fabaceae", "category": "Legume, Oilseed & Cash Crop"},
    {"id": "cucumis_sativus", "scientific": "Cucumis sativus", "common": "Cucumber", "family": "Cucurbitaceae", "category": "Vegetable & Greenhouse Crop"},
    {"id": "monstera_deliciosa", "scientific": "Monstera deliciosa", "common": "Monstera (Swiss Cheese Plant)", "family": "Araceae", "category": "Indoor Houseplant & Tropical Ornamental"},
    {"id": "rosa_hybrida", "scientific": "Rosa × hybrida", "common": "Garden Rose", "family": "Rosaceae", "category": "Ornamental Garden & Cut-Flower Shrub"},
    {"id": "aloe_vera", "scientific": "Aloe vera", "common": "Aloe Vera", "family": "Asphodelaceae", "category": "Succulent, Medicinal & Arid Garden Plant"},
]

# 18 Disease, Pest, and Abiotic Stress Classes
DISEASE_STRESS_CLASSES: List[Dict[str, str]] = [
    {"id": "healthy_vigorous", "name": "Healthy & Vigorous Canopy", "type": "healthy"},
    {"id": "tomato_early_blight", "name": "Early Blight (Alternaria solani)", "type": "fungal"},
    {"id": "tomato_late_blight", "name": "Late Blight (Phytophthora infestans)", "type": "oomycete"},
    {"id": "pepper_bacterial_spot", "name": "Bacterial Leaf Spot (Xanthomonas spp.)", "type": "bacterial"},
    {"id": "tomato_septoria_spot", "name": "Septoria Leaf Spot (Septoria lycopersici)", "type": "fungal"},
    {"id": "powdery_mildew", "name": "Powdery Mildew (Erysiphales)", "type": "fungal"},
    {"id": "downy_mildew", "name": "Downy Mildew (Peronosporaceae)", "type": "oomycete"},
    {"id": "cereal_blast_blight", "name": "Fungal Leaf Blast / Northern Leaf Blight", "type": "fungal"},
    {"id": "foliar_rust", "name": "Foliar & Stem Rust (Puccinia / Uromyces)", "type": "fungal"},
    {"id": "rose_black_spot", "name": "Black Spot / Leaf Scorch (Diplocarpon)", "type": "fungal"},
    {"id": "mosaic_leaf_curl_virus", "name": "Mosaic / Yellow Leaf Curl Viral Complex", "type": "viral"},
    {"id": "root_crown_soft_rot", "name": "Overwatering Root / Crown Rot (Pythium / Phytophthora)", "type": "root_abiotic_biotic"},
    {"id": "nitrogen_deficiency", "name": "Nitrogen (N) Macronutrient Deficiency", "type": "nutrient_deficiency"},
    {"id": "magnesium_iron_chlorosis", "name": "Interveinal Chlorosis (Mg / Fe / K Deficiency)", "type": "nutrient_deficiency"},
    {"id": "calcium_blossom_end_rot", "name": "Calcium Deficiency / Marginal Necrosis", "type": "nutrient_deficiency"},
    {"id": "spider_mites_thrips", "name": "Spider Mites / Thrips Stippling & Webbing", "type": "pest_damage"},
    {"id": "aphids_whiteflies", "name": "Aphid / Whitefly Infestation & Sooty Mold", "type": "pest_damage"},
    {"id": "drought_heat_sunscald", "name": "Abiotic Drought Wilt, VPD Heat Stress & Sunscald", "type": "abiotic_stress"},
]

# 9 Universal Phytopathological Symptom Primitives (works across ANY unseen plant species)
UNIVERSAL_SYMPTOM_PRIMITIVES: List[str] = [
    "necrotic_concentric_rings",
    "water_soaked_blight_lesions",
    "angular_bacterial_spots",
    "white_powdery_mycelia",
    "orange_brown_rust_pustules",
    "interveinal_chlorosis",
    "uniform_lower_leaf_yellowing",
    "stippling_webbing_pest_damage",
    "turgor_loss_abiotic_wilt",
]

# Security, Google Cloud TPU & Operational Constants
MAX_IMAGE_UPLOAD_BYTES: int = 15 * 1024 * 1024  # 15 MB max image/frame upload
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}
GOOGLE_AI_MODEL_NAME = os.environ.get("FLORAMIND_GEMINI_MODEL", "gemini-2.5-flash")
GCP_PROJECT_ID: str = os.environ.get("GOOGLE_CLOUD_PROJECT", "my-project-45563-tpusprint")
GCP_TPU_ZONE: str = os.environ.get("FLORAMIND_TPU_ZONE", "us-central1-a")
GCP_TPU_NAME: str = os.environ.get("FLORAMIND_TPU_NAME", "floramind-tpu-v5e")
GCS_ARTIFACT_BUCKET: str = os.environ.get(
    "FLORAMIND_GCS_BUCKET", f"gs://{GCP_PROJECT_ID}-floramind"
)
