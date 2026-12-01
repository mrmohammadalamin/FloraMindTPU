---
name: floramind-rag-and-safety
description: >-
  Use this skill when building or querying the FloraMind Botanical Knowledge Base, Retrieval-Augmented Generation (RAG) engine, Integrated Pest Management (IPM) remediation planner, or Botanical Safety & Toxicity validator.
---

# FloraMind Botanical RAG, Remediation & Safety Intelligence Skill

This skill enforces scientific rigor, evidence-based cultivation and remediation guidance, and mandatory safety guardrails across all FloraMind TPU outputs.

## 1. Core Epistemic & Safety Principles

1. **Visual Symptom vs. Confirmed Diagnosis**:
   - Every health assessment must state which visual indicators were detected (e.g., *concentric bullseye necrotic rings with yellow chlorotic haloes on lower foliage*) and explain why they match a candidate condition (e.g., *Alternaria solani* — Early Blight) while listing look-alike differentials (e.g., Septoria leaf spot, Magnesium deficiency).
2. **AI Forecast vs. Recorded Observation**:
   - Simulated scenarios (`Day 1, 3, 7, 14, 30`) must carry `simulation_disclaimer` and explicit assumptions (temperature, RH, VPD, intervention adherence).
   - Real recovery monitoring must only use dated user photographs/videos and report quantitative leaf metrics (`ExG`, `VARI`, `ALAP` lesion percentage change).
3. **Non-Consumption & Toxicity Gate**:
   - Never recommend eating or medicinally dosing any plant based on AI identification.
   - Always surface toxicity alerts for humans, children, cats, and dogs (e.g., Solanine/Tomatine alkaloids in *Solanaceae* leaves and stems; Capsaicin irritation in *Capsicum*).
4. **IPM Remediation Hierarchy**:
   - Always order remediation steps from lowest ecological risk to highest:
     1. **Cultural & Environmental Adjustments** (air circulation, drip/base watering instead of overhead wetting, pruning infected lower leaves, tool sterilization)
     2. **Biological & Organic Controls** (*Bacillus subtilis*, *Trichoderma*, neem oil, potassium bicarbonate, copper octanoate)
     3. **Targeted Specialist / Chemical Escalation** (with local regulatory & pre-harvest interval warnings)

## 2. Seed Knowledge & Schemas

- Use [botanical_knowledge_seed.json](./resources/botanical_knowledge_seed.json) for authoritative baseline records on hero crops (Tomato *Solanum lycopersicum*, Chilli Pepper *Capsicum annuum*, Potato *Solanum tuberosum*, Sweet Basil *Ocimum basilicum*, Peace Lily *Spathiphyllum wallisii*, Aloe Vera *Aloe barbadensis*, Monstera *Monstera deliciosa*, Rose *Rosa rubiginosa*, Strawberry *Fragaria × ananassa*, Bell Pepper).
- Validate all safety payloads against [safety_guardrails_schema.json](./resources/safety_guardrails_schema.json).
