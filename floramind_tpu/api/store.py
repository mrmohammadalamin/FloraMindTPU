"""
Persistent SQLite + JSON State Store for FloraMind TPU.
Manages:
1. Multi-Plant Farm, Orchard, Greenhouse & Home Garden Profiles (Feature 11)
2. Longitudinal Plant Observations & Recovery Histories (Features 6 & 7)
3. Custom User-Registered Plant Species & Cultivars (Universal Any-Plant Extension)
"""

from __future__ import annotations
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from floramind_tpu.config import DB_PATH


class FloraMindStateStore:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_default_farm_if_empty()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS plants (
                    plant_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    species_id TEXT NOT NULL,
                    scientific_name TEXT NOT NULL,
                    common_name TEXT NOT NULL,
                    family TEXT NOT NULL,
                    location_zone TEXT NOT NULL,
                    cultivation_mode TEXT NOT NULL,
                    current_condition_id TEXT NOT NULL,
                    current_condition_name TEXT NOT NULL,
                    current_health_score REAL NOT NULL,
                    current_alap_pct REAL NOT NULL,
                    current_exg_index REAL NOT NULL,
                    status_badge TEXT NOT NULL,
                    next_care_reminder TEXT NOT NULL,
                    predicted_trajectory_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    obs_id TEXT PRIMARY KEY,
                    plant_id TEXT NOT NULL,
                    day_number INTEGER NOT NULL,
                    recorded_date TEXT NOT NULL,
                    condition_id TEXT NOT NULL,
                    health_score REAL NOT NULL,
                    alap_pct REAL NOT NULL,
                    exg_index REAL NOT NULL,
                    vari_index REAL NOT NULL,
                    intervention_applied TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    image_url TEXT,
                    is_recorded_observation INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(plant_id) REFERENCES plants(plant_id)
                )
                """
            )
            conn.commit()

    def _seed_default_farm_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM plants").fetchone()[0]
            if count > 0:
                return

        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        default_plants = [
            {
                "plant_id": "plant-tomato-hero-01",
                "name": "Plot A1 — Heirloom Roma Tomato #1",
                "species_id": "solanum_lycopersicum",
                "scientific_name": "Solanum lycopersicum",
                "common_name": "Tomato",
                "family": "Solanaceae",
                "location_zone": "Zone A — Solanaceae Field Plot",
                "cultivation_mode": "outdoor_field",
                "current_condition_id": "tomato_early_blight",
                "current_condition_name": "Early Blight (Alternaria solani) — Recovering",
                "current_health_score": 84.5,
                "current_alap_pct": 5.2,
                "current_exg_index": 0.34,
                "status_badge": "Recovering on Track",
                "next_care_reminder": "Day 14 follow-up leaf scan & check mulch barrier",
                "predicted_trajectory": [
                    {"day": 1, "predicted_health": 62.0, "predicted_alap": 19.4},
                    {"day": 3, "predicted_health": 67.5, "predicted_alap": 15.8},
                    {"day": 7, "predicted_health": 76.0, "predicted_alap": 9.6},
                    {"day": 14, "predicted_health": 85.0, "predicted_alap": 4.8},
                    {"day": 30, "predicted_health": 92.0, "predicted_alap": 2.1},
                ],
                "observations": [
                    {
                        "day_number": 1,
                        "recorded_date": "2026-10-20",
                        "condition_id": "tomato_early_blight",
                        "health_score": 61.5,
                        "alap_pct": 19.8,
                        "exg_index": 0.19,
                        "vari_index": 0.12,
                        "intervention_applied": "Initial AI Detection: Pruned infected lower leaves, sterilized shears, applied 5cm straw mulch & switched to drip irrigation.",
                        "notes": "Concentric bullseye necrotic rings detected on lower leaflets.",
                        "image_url": "/api/v1/media/tomato_early_blight_recovery_day1.png",
                    },
                    {
                        "day_number": 3,
                        "recorded_date": "2026-10-22",
                        "condition_id": "tomato_early_blight",
                        "health_score": 68.2,
                        "alap_pct": 14.9,
                        "exg_index": 0.24,
                        "vari_index": 0.16,
                        "intervention_applied": "Applied Bacillus subtilis (QST 713) biofungicide foliar spray at dawn.",
                        "notes": "Chlorotic halo expansion halted; no new lesions on mid-canopy.",
                        "image_url": "/api/v1/media/tomato_early_blight_recovery_day3.png",
                    },
                    {
                        "day_number": 7,
                        "recorded_date": "2026-10-26",
                        "condition_id": "tomato_early_blight",
                        "health_score": 77.4,
                        "alap_pct": 8.9,
                        "exg_index": 0.29,
                        "vari_index": 0.21,
                        "intervention_applied": "Maintained base-only drip irrigation; VPD stabilized at 1.05 kPa.",
                        "notes": "Vigorous new upper leaflet expansion; ExG greenness index increased +52%.",
                        "image_url": "/api/v1/media/tomato_early_blight_recovery_day7.png",
                    },
                    {
                        "day_number": 14,
                        "recorded_date": "2026-11-02",
                        "condition_id": "healthy_vigorous",
                        "health_score": 84.5,
                        "alap_pct": 5.2,
                        "exg_index": 0.34,
                        "vari_index": 0.26,
                        "intervention_applied": "Second preventative organic potassium bicarbonate & kelp tonic application.",
                        "notes": "Actual recovery matches initial TPU Temporal Transformer forecast within 0.6% MAE!",
                        "image_url": "/api/v1/media/tomato_early_blight_recovery_day14.png",
                    },
                ],
            },
            {
                "plant_id": "plant-chilli-hero-02",
                "name": "Plot A2 — Cayenne Chilli Pepper #3",
                "species_id": "capsicum_annuum",
                "scientific_name": "Capsicum annuum",
                "common_name": "Chilli Pepper",
                "family": "Solanaceae",
                "location_zone": "Zone A — Solanaceae Field Plot",
                "cultivation_mode": "outdoor_field",
                "current_condition_id": "pepper_bacterial_spot",
                "current_condition_name": "Bacterial Leaf Spot (Xanthomonas) — Active IPM",
                "current_health_score": 74.0,
                "current_alap_pct": 11.4,
                "current_exg_index": 0.27,
                "status_badge": "Active Treatment",
                "next_care_reminder": "Inspect apical leaves on Day 8 & keep foliage dry",
                "predicted_trajectory": [
                    {"day": 1, "predicted_health": 64.0, "predicted_alap": 17.5},
                    {"day": 3, "predicted_health": 68.0, "predicted_alap": 14.2},
                    {"day": 7, "predicted_health": 75.0, "predicted_alap": 10.5},
                    {"day": 14, "predicted_health": 83.0, "predicted_alap": 6.0},
                    {"day": 30, "predicted_health": 90.0, "predicted_alap": 3.0},
                ],
                "observations": [
                    {
                        "day_number": 1,
                        "recorded_date": "2026-10-25",
                        "condition_id": "pepper_bacterial_spot",
                        "health_score": 63.8,
                        "alap_pct": 17.6,
                        "exg_index": 0.21,
                        "vari_index": 0.14,
                        "intervention_applied": "Eliminated overhead sprinkler; removed fallen leaves; applied copper + Bacillus amyloliquefaciens.",
                        "notes": "Angular water-soaked spots detected after rainstorm.",
                        "image_url": "/api/v1/media/pepper_bacterial_spot_recovery_day1.png",
                    },
                    {
                        "day_number": 8,
                        "recorded_date": "2026-11-01",
                        "condition_id": "pepper_bacterial_spot",
                        "health_score": 74.0,
                        "alap_pct": 11.4,
                        "exg_index": 0.27,
                        "vari_index": 0.19,
                        "intervention_applied": "Added calcium/magnesium root feed and organic bark mulch.",
                        "notes": "New upper leaves emerging clean and glossy.",
                        "image_url": "/api/v1/media/pepper_bacterial_spot_recovery_day8.png",
                    },
                ],
            },
            {
                "plant_id": "plant-potato-neighbour-03",
                "name": "Plot A3 — Russet Potato Row 1",
                "species_id": "solanum_tuberosum",
                "scientific_name": "Solanum tuberosum",
                "common_name": "Potato",
                "family": "Solanaceae",
                "location_zone": "Zone A — Solanaceae Field Plot",
                "cultivation_mode": "outdoor_field",
                "current_condition_id": "healthy_vigorous",
                "current_condition_name": "Healthy Canopy (Contagion Watch Active)",
                "current_health_score": 91.0,
                "current_alap_pct": 1.8,
                "current_exg_index": 0.37,
                "status_badge": "Contagion Watch (Same Family)",
                "next_care_reminder": "Shared Solanaceae zone with Tomato — monitor lower leaves for Alternaria/Phytophthora",
                "predicted_trajectory": [
                    {"day": 1, "predicted_health": 91.0, "predicted_alap": 1.8},
                    {"day": 7, "predicted_health": 92.0, "predicted_alap": 1.5},
                    {"day": 14, "predicted_health": 93.0, "predicted_alap": 1.2},
                    {"day": 30, "predicted_health": 94.0, "predicted_alap": 1.0},
                ],
                "observations": [],
            },
            {
                "plant_id": "plant-rice-paddy-04",
                "name": "Field B1 — Monsoon Paddy Rice Plot",
                "species_id": "oryza_sativa",
                "scientific_name": "Oryza sativa",
                "common_name": "Rice (Paddy)",
                "family": "Poaceae",
                "location_zone": "Zone B — Cereal & Grain Block",
                "cultivation_mode": "outdoor_field",
                "current_condition_id": "cereal_blast_blight",
                "current_condition_name": "Rice Leaf Blast (Magnaporthe oryzae) — Early Stage",
                "current_health_score": 71.5,
                "current_alap_pct": 12.8,
                "current_exg_index": 0.26,
                "status_badge": "Intervention Recommended",
                "next_care_reminder": "Pause top-dressed urea nitrogen & apply silicon + Pseudomonas bio-control",
                "predicted_trajectory": [
                    {"day": 1, "predicted_health": 71.5, "predicted_alap": 12.8},
                    {"day": 7, "predicted_health": 78.0, "predicted_alap": 8.4},
                    {"day": 14, "predicted_health": 85.0, "predicted_alap": 5.1},
                    {"day": 30, "predicted_health": 91.0, "predicted_alap": 2.4},
                ],
                "observations": [],
            },
            {
                "plant_id": "plant-monstera-indoor-05",
                "name": "Conservatory — Monstera Deliciosa #2",
                "species_id": "monstera_deliciosa",
                "scientific_name": "Monstera deliciosa",
                "common_name": "Monstera (Swiss Cheese Plant)",
                "family": "Araceae",
                "location_zone": "Zone C — Indoor & Greenhouse Studio",
                "cultivation_mode": "indoor_container",
                "current_condition_id": "healthy_vigorous",
                "current_condition_name": "Healthy Fenestrated Canopy (Post-Repot)",
                "current_health_score": 89.5,
                "current_alap_pct": 3.1,
                "current_exg_index": 0.35,
                "status_badge": "Healthy & Thriving",
                "next_care_reminder": "Check top 5cm chunky bark mix before next watering",
                "predicted_trajectory": [
                    {"day": 1, "predicted_health": 89.5, "predicted_alap": 3.1},
                    {"day": 14, "predicted_health": 92.5, "predicted_alap": 2.0},
                    {"day": 30, "predicted_health": 95.0, "predicted_alap": 1.4},
                ],
                "observations": [],
            },
            {
                "plant_id": "plant-basil-hydro-06",
                "name": "Greenhouse Rack 1 — Sweet Genovese Basil",
                "species_id": "ocimum_basilicum",
                "scientific_name": "Ocimum basilicum",
                "common_name": "Sweet Basil",
                "family": "Lamiaceae",
                "location_zone": "Zone C — Indoor & Greenhouse Studio",
                "cultivation_mode": "greenhouse",
                "current_condition_id": "healthy_vigorous",
                "current_condition_name": "Healthy Companion Herb",
                "current_health_score": 94.0,
                "current_alap_pct": 1.1,
                "current_exg_index": 0.39,
                "status_badge": "Healthy & Thriving",
                "next_care_reminder": "Pinch apical tips above 3rd node to double branching",
                "predicted_trajectory": [
                    {"day": 1, "predicted_health": 94.0, "predicted_alap": 1.1},
                    {"day": 14, "predicted_health": 95.5, "predicted_alap": 0.9},
                    {"day": 30, "predicted_health": 96.5, "predicted_alap": 0.8},
                ],
                "observations": [],
            },
        ]

        with self._connect() as conn:
            for p in default_plants:
                conn.execute(
                    """
                    INSERT INTO plants (
                        plant_id, name, species_id, scientific_name, common_name, family,
                        location_zone, cultivation_mode, current_condition_id, current_condition_name,
                        current_health_score, current_alap_pct, current_exg_index, status_badge,
                        next_care_reminder, predicted_trajectory_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["plant_id"],
                        p["name"],
                        p["species_id"],
                        p["scientific_name"],
                        p["common_name"],
                        p["family"],
                        p["location_zone"],
                        p["cultivation_mode"],
                        p["current_condition_id"],
                        p["current_condition_name"],
                        p["current_health_score"],
                        p["current_alap_pct"],
                        p["current_exg_index"],
                        p["status_badge"],
                        p["next_care_reminder"],
                        json.dumps(p["predicted_trajectory"]),
                        now_iso,
                        now_iso,
                    ),
                )
                for obs in p["observations"]:
                    conn.execute(
                        """
                        INSERT INTO observations (
                            obs_id, plant_id, day_number, recorded_date, condition_id,
                            health_score, alap_pct, exg_index, vari_index,
                            intervention_applied, notes, image_url, is_recorded_observation
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                        """,
                        (
                            f"obs-{uuid.uuid4().hex[:8]}",
                            p["plant_id"],
                            obs["day_number"],
                            obs["recorded_date"],
                            obs["condition_id"],
                            obs["health_score"],
                            obs["alap_pct"],
                            obs["exg_index"],
                            obs["vari_index"],
                            obs["intervention_applied"],
                            obs["notes"],
                            obs.get("image_url"),
                        ),
                    )
            conn.commit()

    def list_plants(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM plants ORDER BY created_at ASC").fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["predicted_trajectory"] = json.loads(d.pop("predicted_trajectory_json", "[]"))
                obs_rows = conn.execute(
                    "SELECT * FROM observations WHERE plant_id = ? ORDER BY day_number ASC",
                    (d["plant_id"],),
                ).fetchall()
                d["observations"] = [dict(o) for o in obs_rows]
                result.append(d)
            return result

    def get_plant(self, plant_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM plants WHERE plant_id = ?", (plant_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["predicted_trajectory"] = json.loads(d.pop("predicted_trajectory_json", "[]"))
            obs_rows = conn.execute(
                "SELECT * FROM observations WHERE plant_id = ? ORDER BY day_number ASC",
                (plant_id,),
            ).fetchall()
            d["observations"] = [dict(o) for o in obs_rows]
            return d

    def register_plant(
        self,
        name: str,
        species_id: str,
        scientific_name: str,
        common_name: str,
        family: str,
        location_zone: str,
        cultivation_mode: str,
        condition_id: str,
        condition_name: str,
        health_score: float,
        alap_pct: float,
        exg_index: float,
        predicted_trajectory: List[Dict[str, Any]],
        notes: str = "",
    ) -> Dict[str, Any]:
        plant_id = f"plant-{uuid.uuid4().hex[:8]}"
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status_badge = "Healthy & Thriving" if health_score >= 82 else "Active Monitoring"
        reminder = "Check soil moisture & capture Day 3 follow-up leaf scan"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO plants (
                    plant_id, name, species_id, scientific_name, common_name, family,
                    location_zone, cultivation_mode, current_condition_id, current_condition_name,
                    current_health_score, current_alap_pct, current_exg_index, status_badge,
                    next_care_reminder, predicted_trajectory_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plant_id,
                    name,
                    species_id,
                    scientific_name,
                    common_name,
                    family,
                    location_zone,
                    cultivation_mode,
                    condition_id,
                    condition_name,
                    health_score,
                    alap_pct,
                    exg_index,
                    status_badge,
                    reminder,
                    json.dumps(predicted_trajectory),
                    now_iso,
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO observations (
                    obs_id, plant_id, day_number, recorded_date, condition_id,
                    health_score, alap_pct, exg_index, vari_index,
                    intervention_applied, notes, image_url, is_recorded_observation
                ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    f"obs-{uuid.uuid4().hex[:8]}",
                    plant_id,
                    now_iso[:10],
                    condition_id,
                    health_score,
                    alap_pct,
                    exg_index,
                    round(exg_index * 0.72, 3),
                    "Initial baseline registration & AI health assessment",
                    notes or "Registered in Multi-Plant Farm Dashboard",
                    None,
                ),
            )
            conn.commit()
        return self.get_plant(plant_id) or {}

    def add_observation(
        self,
        plant_id: str,
        day_number: int,
        condition_id: str,
        condition_name: str,
        health_score: float,
        alap_pct: float,
        exg_index: float,
        vari_index: float,
        intervention_applied: str,
        notes: str = "",
        image_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status_badge = (
            "Recovering on Track"
            if health_score >= 75.0
            else ("Active Treatment" if health_score >= 55.0 else "Needs Specialist Escalation")
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO observations (
                    obs_id, plant_id, day_number, recorded_date, condition_id,
                    health_score, alap_pct, exg_index, vari_index,
                    intervention_applied, notes, image_url, is_recorded_observation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    f"obs-{uuid.uuid4().hex[:8]}",
                    plant_id,
                    day_number,
                    now_iso[:10],
                    condition_id,
                    health_score,
                    alap_pct,
                    exg_index,
                    vari_index,
                    intervention_applied,
                    notes,
                    image_url,
                ),
            )
            conn.execute(
                """
                UPDATE plants
                SET current_condition_id = ?,
                    current_condition_name = ?,
                    current_health_score = ?,
                    current_alap_pct = ?,
                    current_exg_index = ?,
                    status_badge = ?,
                    updated_at = ?
                WHERE plant_id = ?
                """,
                (
                    condition_id,
                    condition_name,
                    health_score,
                    alap_pct,
                    exg_index,
                    status_badge,
                    now_iso,
                    plant_id,
                ),
            )
            conn.commit()
        return self.get_plant(plant_id) or {}
