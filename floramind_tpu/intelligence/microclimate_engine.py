"""
Microclimate & IoT Soil Sensor Intelligence Engine for FloraMind TPU.

Computes:
1. Vapor Pressure Deficit (VPD in kPa) from air temperature (°C) and relative humidity (%):
   e_s = 0.61078 * exp((17.27 * T) / (T + 237.3))
   VPD = e_s * (1 - RH / 100)
2. Fungal Disease Severity Value (DSV / Tom-Cast & Wallin Blight Risk Score, 0-100)
   from temperature, relative humidity, estimated leaf wetness hours, and rainfall.
3. Optional IoT Soil Sensor evaluation (soil_moisture_pct, soil_temp_c, soil_ph, soil_ec_ds_m).
4. Differential partitioning between Abiotic Environmental Stress and Biotic Pathogen Pressure
   with actionable microclimate & irrigation adjustments.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


class MicroclimateAndSensorEngine:
    """
    Deterministic agro-meteorological and soil telemetry engine that quantifies
    atmospheric Vapor Pressure Deficit (VPD), Fungal Disease Severity Values (DSV),
    root-zone soil stress, and biotic vs. abiotic stress drivers.
    """

    # Optimal VPD ranges (kPa) by crop growth stage / category
    VPD_ZONES = [
        (0.0, 0.40, "LOW_TRANSPIRATION_FUNGAL_RISK", "Dangerously humid air; guttation and fungal/oomycete sporulation favored."),
        (0.40, 0.80, "OPTIMAL_PROPAGATION_EARLY_VEGETATIVE", "Ideal for cuttings, seedlings, leafy herbs, and tropical houseplants."),
        (0.80, 1.25, "OPTIMAL_MATURE_VEGETATIVE_FLOWERING", "Optimal stomatal conductance and CO2 assimilation for most crops."),
        (1.25, 1.60, "ELEVATED_TRANSPIRATION_DEMAND", "High evaporative demand; monitor root-zone moisture and calcium transport."),
        (1.60, 2.20, "HIGH_VPD_STOMATAL_CLOSURE", "Plants close stomata to conserve water; leaf rolling and tip burn risk."),
        (2.20, 99.0, "EXTREME_ABIOTIC_HEAT_DROUGHT_STRESS", "Severe turgor loss, blossom drop, and sunscald risk."),
    ]

    def compute_saturation_vapor_pressure_kpa(self, temp_c: float) -> float:
        """
        Tetens equation for Saturation Vapor Pressure e_s (in kPa) at temperature T (°C):
        e_s = 0.61078 * exp((17.27 * T) / (T + 237.3))
        """
        t = float(temp_c)
        return 0.61078 * math.exp((17.27 * t) / (t + 237.3))

    def compute_vpd_kpa(self, temp_c: float, relative_humidity_pct: float) -> float:
        """
        Computes atmospheric Vapor Pressure Deficit (VPD in kPa):
        VPD = e_s * (1 - RH / 100)
        """
        rh = max(0.0, min(100.0, float(relative_humidity_pct)))
        es = self.compute_saturation_vapor_pressure_kpa(temp_c)
        vpd = es * (1.0 - (rh / 100.0))
        return round(max(0.0, vpd), 4)

    def classify_vpd_zone(self, vpd_kpa: float) -> Dict[str, Any]:
        """Classifies VPD into physiological plant transpiration zones."""
        for low, high, code, description in self.VPD_ZONES:
            if low <= vpd_kpa < high:
                return {
                    "zone_code": code,
                    "vpd_kpa": round(vpd_kpa, 3),
                    "optimal_band_kpa": [0.6, 1.3],
                    "physiological_interpretation": description,
                }
        return {
            "zone_code": "EXTREME_ABIOTIC_HEAT_DROUGHT_STRESS",
            "vpd_kpa": round(vpd_kpa, 3),
            "optimal_band_kpa": [0.6, 1.3],
            "physiological_interpretation": "Extreme evaporative demand causing rapid wilting.",
        }

    def compute_fungal_dsv_score(
        self,
        temp_c: float,
        relative_humidity_pct: float,
        leaf_wetness_hours: Optional[float] = None,
        rainfall_mm: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Computes Fungal Disease Severity Value (DSV 0-100 continuous scale and 0-4 daily Tom-Cast/Wallin index)
        from air temperature (°C), relative humidity (%), estimated leaf wetness duration (hours), and rainfall (mm).
        """
        t = float(temp_c)
        rh = max(0.0, min(100.0, float(relative_humidity_pct)))
        rain = max(0.0, float(rainfall_mm))

        # Estimate leaf wetness duration if not explicitly provided by a sensor
        if leaf_wetness_hours is None:
            est_wetness = 0.0
            if rh >= 90.0:
                est_wetness += 8.0 + (rh - 90.0) * 0.8
            elif rh >= 80.0:
                est_wetness += (rh - 80.0) * 0.6
            elif rh >= 70.0:
                est_wetness += (rh - 70.0) * 0.2
            if rain > 0.5:
                est_wetness += min(12.0, 2.5 + rain * 0.45)
            wet_hours = min(24.0, est_wetness)
        else:
            wet_hours = max(0.0, min(24.0, float(leaf_wetness_hours)))

        # Temperature suitability curve for foliar fungal/oomycete infection (peaks 17-26°C)
        if t < 7.0 or t > 37.0:
            temp_factor = 0.05
        elif 15.0 <= t <= 27.0:
            temp_factor = 1.0
        elif 10.0 <= t < 15.0:
            temp_factor = 0.55 + 0.45 * ((t - 10.0) / 5.0)
        elif 27.0 < t <= 32.0:
            temp_factor = 1.0 - 0.50 * ((t - 27.0) / 5.0)
        else:
            temp_factor = 0.25

        # Wetness + Humidity + Rain splash score
        wetness_component = min(55.0, (wet_hours / 16.0) * 55.0)
        rh_component = max(0.0, ((rh - 55.0) / 45.0) * 30.0)
        rain_splash_component = min(15.0, (rain / 15.0) * 15.0)

        raw_dsv = (wetness_component + rh_component + rain_splash_component) * temp_factor

        # Powdery mildew (Erysiphales) can still develop at moderate-high RH (60-80%) in warm dry-leaf conditions
        if 18.0 <= t <= 28.0 and 55.0 <= rh <= 80.0 and wet_hours < 3.0:
            raw_dsv = max(raw_dsv, 28.0)

        dsv_100 = round(max(0.0, min(100.0, raw_dsv)), 1)

        # Classic Tom-Cast / Wallin 0-4 daily DSV integer equivalent
        if dsv_100 < 20.0:
            tomcast_dsv = 0
            risk_level = "LOW"
        elif dsv_100 < 42.0:
            tomcast_dsv = 1
            risk_level = "MODERATE"
        elif dsv_100 < 65.0:
            tomcast_dsv = 2
            risk_level = "ELEVATED"
        elif dsv_100 < 82.0:
            tomcast_dsv = 3
            risk_level = "HIGH"
        else:
            tomcast_dsv = 4
            risk_level = "CRITICAL_EPIPHYTOTIC"

        favored_pathogens: List[str] = []
        if 12.0 <= t <= 22.0 and (rh >= 85.0 or wet_hours >= 8.0):
            favored_pathogens.append("Oomycetes: Late Blight (Phytophthora infestans) & Downy Mildew (Peronospora)")
        if 20.0 <= t <= 30.0 and (rh >= 78.0 or wet_hours >= 6.0):
            favored_pathogens.append("Fungal Necrotrophs: Early Blight (Alternaria), Septoria, Rice Blast (Magnaporthe), Black Spot (Diplocarpon)")
        if 22.0 <= t <= 32.0 and (rain >= 2.0 or wet_hours >= 5.0):
            favored_pathogens.append("Foliar Bacteria: Bacterial Leaf Spot & Blight (Xanthomonas / Pseudomonas via rain/irrigation splash)")
        if 18.0 <= t <= 29.0 and 50.0 <= rh <= 82.0 and rain < 2.0:
            favored_pathogens.append("Biotrophic Fungi: Powdery Mildew (Erysiphales — thrives in humid canopy pockets without free leaf water)")
        if t >= 27.0 and rh < 50.0:
            favored_pathogens.append("Arthropod Pests: Two-Spotted Spider Mites (Tetranychus urticae) & Thrips reproduce rapidly in hot, dry VPD conditions")

        return {
            "dsv_score_0_100": dsv_100,
            "tomcast_daily_dsv_0_4": tomcast_dsv,
            "risk_level": risk_level,
            "effective_leaf_wetness_hours": round(wet_hours, 2),
            "rainfall_mm": round(rain, 2),
            "temperature_suitability_factor": round(temp_factor, 3),
            "favored_pathogen_groups": favored_pathogens,
        }

    def evaluate_soil_sensors(
        self,
        soil_moisture_pct: Optional[float] = None,
        soil_temp_c: Optional[float] = None,
        soil_ph: Optional[float] = None,
        soil_ec_ds_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates optional IoT Soil Sensor readings (volumetric moisture %, soil temperature °C,
        root-zone pH, and electrical conductivity EC in dS/m).
        """
        sensor_present = any(
            v is not None for v in (soil_moisture_pct, soil_temp_c, soil_ph, soil_ec_ds_m)
        )
        soil_alerts: List[str] = []
        soil_adjustments: List[str] = []
        stress_flags: List[str] = []

        moisture_status = "UNMEASURED"
        if soil_moisture_pct is not None:
            sm = float(soil_moisture_pct)
            if sm < 22.0:
                moisture_status = "DEFICIT_DROUGHT"
                stress_flags.append("root_zone_water_deficit")
                soil_alerts.append(
                    f"Low volumetric soil moisture ({sm:.1f}%): root zone approaching permanent wilting point; impairs Calcium mass-flow (Blossom End Rot risk)."
                )
                soil_adjustments.append(
                    "Deliver deep, slow drip irrigation to restore volumetric soil moisture to 40-65% field capacity and apply 5 cm organic mulch."
                )
            elif sm > 78.0:
                moisture_status = "SATURATED_HYPOXIA_RISK"
                stress_flags.append("root_zone_hypoxia_waterlogging")
                soil_alerts.append(
                    f"Saturated soil moisture ({sm:.1f}%): anaerobic root-zone hypoxia favors Pythium, Phytophthora, and Pectobacterium root/crown rot."
                )
                soil_adjustments.append(
                    "Suspend irrigation immediately, aerate compacted topsoil, verify pot/bed drainage outlets, and allow top 5 cm of substrate to dry."
                )
            else:
                moisture_status = "OPTIMAL_FIELD_CAPACITY"

        ph_status = "UNMEASURED"
        if soil_ph is not None:
            ph = float(soil_ph)
            if ph < 5.4:
                ph_status = "STRONGLY_ACIDIC_LOCKOUT"
                stress_flags.append("acidic_ph_nutrient_lockout")
                soil_alerts.append(
                    f"Acidic root-zone pH ({ph:.2f}): reduces Calcium, Magnesium, Phosphorus, and Molybdenum bioavailability while risking Al/Mn toxicity."
                )
                soil_adjustments.append(
                    "Amend soil gradually with dolomitic limestone (supplying Ca + Mg) to raise root-zone pH toward 6.0-6.8 (except acid-loving crops like Potato/Blueberry)."
                )
            elif ph > 7.2:
                ph_status = "ALKALINE_MICRONUTRIENT_LOCKOUT"
                stress_flags.append("alkaline_ph_iron_lockout")
                soil_alerts.append(
                    f"Alkaline root-zone pH ({ph:.2f}): precipitates Iron (Fe), Manganese (Mn), Zinc (Zn), and Phosphorus, triggering young-leaf interveinal chlorosis."
                )
                soil_adjustments.append(
                    "Apply chelated iron (Fe-EDDHA stable up to pH 9.0) and acidifying organic compost or elemental sulfur to bring root-zone pH toward 6.2-6.8."
                )
            else:
                ph_status = "OPTIMAL_BIOAVAILABILITY"

        ec_status = "UNMEASURED"
        if soil_ec_ds_m is not None:
            ec = float(soil_ec_ds_m)
            if ec < 0.6:
                ec_status = "LOW_FERTILITY_OLIGOTROPHIC"
                stress_flags.append("low_ec_nutrient_depletion")
                soil_alerts.append(
                    f"Low soil electrical conductivity ({ec:.2f} dS/m): depleted soluble macronutrients (N-P-K) in root zone."
                )
                soil_adjustments.append(
                    "Feed with balanced organic or water-soluble fertilizer (target EC 1.2-2.2 dS/m for most vegetables/herbs)."
                )
            elif ec > 3.2:
                ec_status = "SALINITY_OSMOTIC_STRESS"
                stress_flags.append("high_ec_osmotic_salt_burn")
                soil_alerts.append(
                    f"Elevated soil salinity/EC ({ec:.2f} dS/m): osmotic root burn causes marginal leaf scorch and physiological drought."
                )
                soil_adjustments.append(
                    "Leach root zone with low-EC clean water and pause synthetic fertilizer salts until runoff EC drops below 2.2 dS/m."
                )
            else:
                ec_status = "OPTIMAL_IONIC_STRENGTH"

        temp_status = "UNMEASURED"
        if soil_temp_c is not None:
            st = float(soil_temp_c)
            if st < 12.0:
                temp_status = "ROOT_CHILLING_INHIBITION"
                stress_flags.append("cold_soil_phosphorus_inhibition")
                soil_alerts.append(
                    f"Cold soil temperature ({st:.1f}°C): suppresses root hydraulic conductivity and Phosphorus uptake (purpling/stunting)."
                )
                soil_adjustments.append(
                    "Use dark thermal mulch, cloches, or daytime warm-water irrigation to warm root zone above 15°C."
                )
            elif st > 31.0:
                temp_status = "ROOT_HEAT_HYPOXIA"
                stress_flags.append("high_soil_temp_root_stress")
                soil_alerts.append(
                    f"High root-zone temperature ({st:.1f}°C): accelerates root respiration and depletes dissolved oxygen."
                )
                soil_adjustments.append(
                    "Apply reflective straw/organic mulch (5-8 cm) to insulate roots and irrigate during cool early-morning hours."
                )
            else:
                temp_status = "OPTIMAL_ROOT_THERMAL_ZONE"

        return {
            "iot_sensors_connected": sensor_present,
            "readings": {
                "soil_moisture_pct": soil_moisture_pct,
                "soil_temp_c": soil_temp_c,
                "soil_ph": soil_ph,
                "soil_ec_ds_m": soil_ec_ds_m,
            },
            "status_by_channel": {
                "moisture": moisture_status,
                "ph": ph_status,
                "electrical_conductivity": ec_status,
                "soil_temperature": temp_status,
            },
            "stress_flags": stress_flags,
            "soil_alerts": soil_alerts,
            "soil_adjustments": soil_adjustments,
        }

    def evaluate_microclimate(
        self,
        temp_c: float = 24.0,
        relative_humidity_pct: float = 65.0,
        leaf_wetness_hours: Optional[float] = None,
        rainfall_mm: float = 0.0,
        soil_moisture_pct: Optional[float] = None,
        soil_temp_c: Optional[float] = None,
        soil_ph: Optional[float] = None,
        soil_ec_ds_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Comprehensive agro-climatic & IoT sensor synthesis.
        Distinguishes Abiotic Environmental Stress from Biotic Pathogen Pressure
        and generates actionable microclimate adjustments.
        """
        t = float(temp_c)
        rh = max(0.0, min(100.0, float(relative_humidity_pct)))
        es = self.compute_saturation_vapor_pressure_kpa(t)
        ea = es * (rh / 100.0)
        vpd = self.compute_vpd_kpa(t, rh)
        vpd_zone = self.classify_vpd_zone(vpd)
        dsv = self.compute_fungal_dsv_score(
            temp_c=t,
            relative_humidity_pct=rh,
            leaf_wetness_hours=leaf_wetness_hours,
            rainfall_mm=rainfall_mm,
        )
        soil_eval = self.evaluate_soil_sensors(
            soil_moisture_pct=soil_moisture_pct,
            soil_temp_c=soil_temp_c,
            soil_ph=soil_ph,
            soil_ec_ds_m=soil_ec_ds_m,
        )

        abiotic_factors: List[str] = []
        biotic_factors: List[str] = []
        actionable_adjustments: List[str] = []

        # Atmospheric abiotic stress checks
        if vpd >= 1.60:
            abiotic_factors.append(
                f"High Vapor Pressure Deficit (VPD = {vpd:.2f} kPa at {t:.1f}°C, {rh:.0f}% RH) driving stomatal closure, leaf rolling, and transpiration wilt."
            )
            actionable_adjustments.append(
                "Lower VPD toward 0.8-1.25 kPa by deploying 30-40% shade cloth at solar noon, misting walkways (not foliage), and deep-watering roots at dawn."
            )
        if t >= 34.0:
            abiotic_factors.append(
                f"Heatwave thermal stress ({t:.1f}°C): photosystem II inhibition, pollen sterility, and sunscald risk."
            )
            actionable_adjustments.append(
                "Increase greenhouse ventilation/evaporative cooling and apply foliar kelp/seaweed biostimulant in early morning."
            )
        elif t <= 8.0:
            abiotic_factors.append(
                f"Chilling / frost injury risk ({t:.1f}°C): membrane lipid phase transition and cytoplasmic leakage in tropical/warm-season crops."
            )
            actionable_adjustments.append(
                "Cover frost-sensitive crops with breathable spun-bond row cover before sunset and pre-irrigate soil to release latent heat overnight."
            )

        # Soil abiotic stress checks
        abiotic_factors.extend(soil_eval["soil_alerts"])
        actionable_adjustments.extend(soil_eval["soil_adjustments"])

        # Biotic pathogen pressure checks
        dsv_score = dsv["dsv_score_0_100"]
        if dsv_score >= 42.0 or vpd < 0.40:
            biotic_factors.append(
                f"Elevated Fungal/Oomycete Disease Severity Value (DSV = {dsv_score:.1f}/100, Tom-Cast = {dsv['tomcast_daily_dsv_0_4']}/4, VPD = {vpd:.2f} kPa)."
            )
            biotic_factors.extend(dsv["favored_pathogen_groups"])
            actionable_adjustments.append(
                "Eliminate overhead leaf wetting, prune dense lower canopy for cross-ventilation, and apply preventative biological fungicide (Bacillus subtilis / potassium bicarbonate) ahead of wet nights."
            )
        elif dsv["favored_pathogen_groups"]:
            biotic_factors.extend(dsv["favored_pathogen_groups"])

        # Determine primary stress classification
        has_abiotic = len(abiotic_factors) > 0
        has_biotic = dsv_score >= 42.0 or (vpd < 0.45 and rh >= 85.0)

        if has_abiotic and has_biotic:
            primary_driver = "CO_STRESS_ABIOTIC_AND_BIOTIC"
            summary = (
                "Compounded environmental and pathogen pressure detected: root/thermal abiotic stress weakens host defenses while humidity/wetness favors infection."
            )
        elif has_abiotic:
            primary_driver = "ABIOTIC_ENVIRONMENTAL_STRESS"
            summary = (
                "Abiotic environmental/edaphic stress is the primary driver (check VPD, temperature extremes, soil moisture, or pH lockout before applying fungicides)."
            )
        elif has_biotic:
            primary_driver = "BIOTIC_PATHOGEN_INFECTION_WINDOW"
            summary = (
                "High biotic pathogen infection pressure driven by prolonged leaf wetness, high relative humidity, and favorable spore germination temperatures."
            )
        else:
            primary_driver = "OPTIMAL_MICROCLIMATE_HOMEOSTASIS"
            summary = (
                f"Microclimate is balanced (VPD = {vpd:.2f} kPa, DSV = {dsv_score:.1f}/100). Maintain routine preventative scouting."
            )
            if not actionable_adjustments:
                actionable_adjustments.append(
                    "Maintain current morning base-watering schedule and weekly underside-leaf scouting."
                )

        # Temporal disease progression velocity multiplier (0.5x to 2.0x)
        progression_multiplier = round(
            max(0.5, min(2.0, 0.75 + (dsv_score / 100.0) * 0.95 + (0.25 if has_abiotic else 0.0))),
            3,
        )

        return {
            "air_temperature_c": round(t, 2),
            "relative_humidity_pct": round(rh, 2),
            "saturation_vapor_pressure_kpa": round(es, 4),
            "actual_vapor_pressure_kpa": round(ea, 4),
            "vpd_kpa": vpd,
            "vpd_zone": vpd_zone,
            "fungal_dsv": dsv,
            "dsv_score_0_100": dsv_score,
            "iot_soil_evaluation": soil_eval,
            "stress_partitioning": {
                "primary_stress_driver": primary_driver,
                "diagnostic_summary": summary,
                "abiotic_stress_detected": has_abiotic,
                "biotic_pathogen_window_active": has_biotic,
                "abiotic_stress_factors": abiotic_factors,
                "biotic_pathogen_factors": biotic_factors,
            },
            "temporal_progression_multiplier": progression_multiplier,
            "actionable_microclimate_adjustments": actionable_adjustments,
        }
