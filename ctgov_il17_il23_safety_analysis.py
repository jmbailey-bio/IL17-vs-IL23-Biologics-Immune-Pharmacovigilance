#!/usr/bin/env python3
"""Pillar 1: Live ClinicalTrials.gov API v2 Phase 3/4 RCT Safety Meta-Analysis
for IL-17 (Secukinumab, Ixekizumab, Brodalumab, Bimekizumab) Versus
IL-23 p19 (Guselkumab, Risankizumab, Tildrakizumab, Mirikizumab) Biologics.

Design & Integrity Rules:
- 100% live-queried from https://clinicaltrials.gov/api/v2/studies/<NCT> (cached in .cache/ctgov/).
- Strictly separates seriousEvents (SAEs) from otherEvents (frequent non-serious TEAEs above trial threshold).
- Strictly selects matched randomized exposure periods (no OLE rollover or crossover contamination).
- Computes exact composite multi-PT [LB, UB] bounds (LB = max single PT, UB = min(N, sum PTs), 0 <= LB <= UB <= N).
- Computes Yusuf-Peto OR (primary), Mantel-Haenszel OR, DerSimonian-Laird OR, I^2, Cochran Q_between, and BH FDR.
- Outputs:
    ctgov_il17_il23_trial_metadata.csv
    ctgov_il17_il23_events.csv
    ctgov_il17_il23_meta_summary.csv
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "ctgov"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "AcademicPharmacovigilanceResearch/1.0 (mailto:jacob.michael.bailey@gmail.com)"

# ---------------------------------------------------------------------------
# Curated Registry Trial Definitions (strictly matched randomized periods)
# ---------------------------------------------------------------------------
# Each entry defines one independent randomized comparison unit:
#   unit_id, nct, trial_name, comparison_type, setting, disease, weeks,
#   exp_drug, exp_class, exp_subclass, exp_groups,
#   ctrl_drug, ctrl_class, ctrl_groups, primary_pool, notes
TRIAL_UNITS: list[dict[str, Any]] = [
    # === A. DIRECT HEAD-TO-HEAD IL-17 vs IL-23 p19 (Primary Matched Periods) ===
    {
        "unit_id": "ECLIPSE_H2H", "nct": "NCT03090100", "trial_name": "ECLIPSE",
        "comparison_type": "H2H_IL17_vs_IL23", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 56, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG001"], "ctrl_drug": "guselkumab", "ctrl_class": "IL-23",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "56w H2H SEC vs GUS",
    },
    {
        "unit_id": "IMMerge_H2H", "nct": "NCT03478787", "trial_name": "IMMerge",
        "comparison_type": "H2H_IL17_vs_IL23", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 52, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000"], "ctrl_drug": "risankizumab", "ctrl_class": "IL-23",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "52w+FU H2H SEC vs RISA",
    },
    {
        "unit_id": "IXORA-R_H2H", "nct": "NCT03573323", "trial_name": "IXORA-R",
        "comparison_type": "H2H_IL17_vs_IL23", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 24, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000"], "ctrl_drug": "guselkumab", "ctrl_class": "IL-23",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "24w active H2H IXE vs GUS (excl post-tx FU)",
    },
    {
        "unit_id": "OASIS-2_H2H_IND", "nct": "NCT03535194", "trial_name": "OASIS-2 (Induction)",
        "comparison_type": "H2H_IL17_vs_IL23", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG001"], "ctrl_drug": "mirikizumab", "ctrl_class": "IL-23",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "16w Induction H2H SEC vs MIRI",
    },
    {
        "unit_id": "OASIS-2_H2H_MAINT", "nct": "NCT03535194", "trial_name": "OASIS-2 (Maintenance)",
        "comparison_type": "H2H_IL17_vs_IL23_SENS", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 36, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG004"], "ctrl_drug": "mirikizumab", "ctrl_class": "IL-23",
        "ctrl_groups": ["EG005", "EG006"], "primary_pool": False, "notes": "W16-52 Maint H2H SEC vs MIRI (sensitivity)",
    },

    # === B. DIRECT HEAD-TO-HEAD DUAL IL-17A/F vs SELECTIVE IL-17A ===
    {
        "unit_id": "BE_RADIANT_ITP16", "nct": "NCT03536884", "trial_name": "BE RADIANT (W0-16)",
        "comparison_type": "H2H_IL17AF_vs_IL17A", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG000"], "ctrl_drug": "secukinumab", "ctrl_class": "IL-17",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "16w ITP BKZ vs SEC",
    },
    {
        "unit_id": "BE_RADIANT_W48", "nct": "NCT03536884", "trial_name": "BE RADIANT (W0-48)",
        "comparison_type": "H2H_IL17AF_vs_IL17A_SENS", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 48, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG003"], "ctrl_drug": "secukinumab", "ctrl_class": "IL-17",
        "ctrl_groups": ["EG004"], "primary_pool": False, "notes": "48w ITP+MTP BKZ Q4W vs SEC Q4W",
    },

    # === C. PLACEBO-CONTROLLED PHASE 3 RCTs — IL-17 AXIS (Non-IBD) ===
    # Secukinumab (IL-17A)
    {
        "unit_id": "ERASURE_PBO", "nct": "NCT01365455", "trial_name": "ERASURE",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "12w Induction SEC 150/300 vs PBO",
    },
    {
        "unit_id": "FIXTURE_PBO", "nct": "NCT01358578", "trial_name": "FIXTURE",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "12w Induction SEC 150/300 vs PBO",
    },
    {
        "unit_id": "FUTURE5_PBO", "nct": "NCT02404350", "trial_name": "FUTURE 5",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000", "EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG004"], "primary_pool": True, "notes": "Up to 24w SEC 150/300 vs PBO (excl EG003 crossover)",
    },
    {
        "unit_id": "OASIS-2_SEC_PBO", "nct": "NCT03535194", "trial_name": "OASIS-2 (SEC vs PBO)",
        "comparison_type": "PBO_CONTROLLED_SHARED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": False, "notes": "16w Ind SEC vs PBO (shared PBO arm w/ MIRI)",
    },
    # Ixekizumab (IL-17A)
    {
        "unit_id": "UNCOVER-1_PBO", "nct": "NCT01474512", "trial_name": "UNCOVER-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w Induction IXE Q4W/Q2W vs PBO",
    },
    {
        "unit_id": "UNCOVER-2_PBO", "nct": "NCT01597245", "trial_name": "UNCOVER-2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w Induction IXE Q4W/Q2W vs PBO",
    },
    {
        "unit_id": "UNCOVER-3_PBO", "nct": "NCT01646177", "trial_name": "UNCOVER-3",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w Induction IXE Q4W/Q2W vs PBO",
    },
    {
        "unit_id": "SPIRIT-P1_PBO", "nct": "NCT01695239", "trial_name": "SPIRIT-P1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "24w Double-Blind IXE vs PBO",
    },
    {
        "unit_id": "SPIRIT-P2_PBO", "nct": "NCT02349295", "trial_name": "SPIRIT-P2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "24w Double-Blind IXE vs PBO",
    },
    {
        "unit_id": "COAST-V_PBO", "nct": "NCT02696785", "trial_name": "COAST-V",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Axial Spondyloarthritis",
        "weeks": 16, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Blinded IXE vs PBO",
    },
    {
        "unit_id": "COAST-W_PBO", "nct": "NCT02696798", "trial_name": "COAST-W",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Axial Spondyloarthritis",
        "weeks": 16, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "16w Blinded IXE vs PBO",
    },
    {
        "unit_id": "COAST-X_PBO", "nct": "NCT02757352", "trial_name": "COAST-X",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Axial Spondyloarthritis",
        "weeks": 52, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "52w Double-Blind IXE vs PBO",
    },
    # Brodalumab (IL-17RA)
    {
        "unit_id": "AMAGINE-1_PBO", "nct": "NCT01708590", "trial_name": "AMAGINE-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "brodalumab", "exp_class": "IL-17", "exp_subclass": "IL-17RA",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "12w Induction BRO 210/140 vs PBO",
    },
    {
        "unit_id": "AMAGINE-2_PBO", "nct": "NCT01708603", "trial_name": "AMAGINE-2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "brodalumab", "exp_class": "IL-17", "exp_subclass": "IL-17RA",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG003"], "primary_pool": True, "notes": "12w Induction BRO 210/140 vs PBO",
    },
    {
        "unit_id": "AMAGINE-3_PBO", "nct": "NCT01708629", "trial_name": "AMAGINE-3",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "brodalumab", "exp_class": "IL-17", "exp_subclass": "IL-17RA",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "12w Induction BRO 210/140 vs PBO",
    },
    {
        "unit_id": "AMVISION-1_PBO", "nct": "NCT02029495", "trial_name": "AMVISION-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "brodalumab", "exp_class": "IL-17", "exp_subclass": "IL-17RA",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "24w Double-Blind BRO 210/140 vs PBO",
    },
    {
        "unit_id": "AMVISION-2_PBO", "nct": "NCT02024646", "trial_name": "AMVISION-2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "brodalumab", "exp_class": "IL-17", "exp_subclass": "IL-17RA",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "24w Double-Blind BRO 210/140 vs PBO",
    },
    # Bimekizumab (IL-17A/F)
    {
        "unit_id": "BE_VIVID_PBO", "nct": "NCT03370133", "trial_name": "BE VIVID",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Initial Period BKZ vs PBO",
    },
    {
        "unit_id": "BE_READY_PBO", "nct": "NCT03410992", "trial_name": "BE READY",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Initial Period BKZ vs PBO",
    },
    {
        "unit_id": "BE_OPTIMAL_PBO", "nct": "NCT03895203", "trial_name": "BE OPTIMAL",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w DBP BKZ vs PBO",
    },
    {
        "unit_id": "BE_COMPLETE_PBO", "nct": "NCT03896581", "trial_name": "BE COMPLETE",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w DBP BKZ vs PBO",
    },
    {
        "unit_id": "BE_MOBILE_1_PBO", "nct": "NCT03928704", "trial_name": "BE MOBILE 1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Axial Spondyloarthritis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Global DBP BKZ vs PBO",
    },
    {
        "unit_id": "BE_MOBILE_2_PBO", "nct": "NCT03928743", "trial_name": "BE MOBILE 2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Axial Spondyloarthritis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w DBP BKZ vs PBO",
    },
    {
        "unit_id": "BE_HEARD_I_PBO", "nct": "NCT04242446", "trial_name": "BE HEARD I",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Hidradenitis Suppurativa",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w ITP BKZ vs PBO",
    },
    {
        "unit_id": "BE_HEARD_II_PBO", "nct": "NCT04242498", "trial_name": "BE HEARD II",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Hidradenitis Suppurativa",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w ITP BKZ vs PBO",
    },

    # === D. PLACEBO-CONTROLLED PHASE 3 RCTs — IL-23 p19 AXIS (Non-IBD) ===
    {
        "unit_id": "VOYAGE1_PBO", "nct": "NCT02207231", "trial_name": "VOYAGE 1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w PCP GUS vs PBO",
    },
    {
        "unit_id": "VOYAGE2_PBO", "nct": "NCT02207244", "trial_name": "VOYAGE 2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w PCP GUS vs PBO",
    },
    {
        "unit_id": "DISCOVER1_PBO", "nct": "NCT03162796", "trial_name": "DISCOVER-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "24w CP GUS vs PBO",
    },
    {
        "unit_id": "DISCOVER2_PBO", "nct": "NCT03158285", "trial_name": "DISCOVER-2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "24w CP GUS vs PBO",
    },
    {
        "unit_id": "UltIMMa1_PBO", "nct": "NCT02684370", "trial_name": "UltIMMa-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Part A RISA vs PBO",
    },
    {
        "unit_id": "UltIMMa2_PBO", "nct": "NCT02684357", "trial_name": "UltIMMa-2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Part A RISA vs PBO",
    },
    {
        "unit_id": "KEEPsAKE1_PBO", "nct": "NCT03675308", "trial_name": "KEEPsAKE 1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "24w RISA vs PBO",
    },
    {
        "unit_id": "KEEPsAKE2_PBO", "nct": "NCT03671148", "trial_name": "KEEPsAKE 2",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "24w RISA vs PBO",
    },
    {
        "unit_id": "reSURFACE1_PBO", "nct": "NCT01722331", "trial_name": "reSURFACE 1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "tildrakizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "12w Part 1 TILD 200/100 vs PBO",
    },
    {
        "unit_id": "OASIS1_PBO", "nct": "NCT03482011", "trial_name": "OASIS-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "mirikizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Induction MIRI vs PBO",
    },
    {
        "unit_id": "OASIS2_MIRI_PBO", "nct": "NCT03535194", "trial_name": "OASIS-2 (MIRI vs PBO)",
        "comparison_type": "PBO_CONTROLLED_SHARED", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "mirikizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": False, "notes": "16w Ind MIRI vs PBO (shared PBO arm w/ SEC)",
    },

    # === E. PLACEBO-CONTROLLED PHASE 3 RCTs — IL-23 p19 AXIS (IBD: Crohn's & UC) ===
    {
        "unit_id": "QUASAR_IS1_PBO", "nct": "NCT04033445", "trial_name": "QUASAR (IS-1 Ind)",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 12, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w pure Induction GUS IV vs PBO",
    },
    {
        "unit_id": "QUASAR_IS2_PBO", "nct": "NCT04033445", "trial_name": "QUASAR (IS-2 Ind)",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 12, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG006"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG005"], "primary_pool": True, "notes": "12w pure Induction GUS IV vs PBO",
    },
    {
        "unit_id": "QUASAR_MS_PBO", "nct": "NCT04033445", "trial_name": "QUASAR (Maintenance)",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 44, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG010", "EG011"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG009"], "primary_pool": True, "notes": "44w Randomized Maint GUS SC vs PBO",
    },
    {
        "unit_id": "ASTRO_W24_PBO", "nct": "NCT05528510", "trial_name": "ASTRO (W24 Registry)",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 24, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "24w SC GUS vs PBO (pre-rescue); W48 in PMID:43138782",
    },
    {
        "unit_id": "GRAVITI_PBO", "nct": "NCT05197049", "trial_name": "GRAVITI",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 48, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "48w SC GUS vs PBO (W16 rescue separated in EG001)",
    },
    {
        "unit_id": "GALAXI2_PBO", "nct": "NCT03466411", "trial_name": "GALAXI-2",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 48, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG006", "EG007"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG009"], "primary_pool": True, "notes": "48w GUS vs PBO (post-crossover UST separated in EG010)",
    },
    {
        "unit_id": "GALAXI3_PBO", "nct": "NCT03466411", "trial_name": "GALAXI-3",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 48, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG011", "EG012"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG014"], "primary_pool": True, "notes": "48w GUS vs PBO (post-crossover UST separated in EG015)",
    },
    {
        "unit_id": "ADVANCE_PBO", "nct": "NCT03105128", "trial_name": "ADVANCE",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 12, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w pure Induction P1 RISA IV vs PBO",
    },
    {
        "unit_id": "MOTIVATE_PBO", "nct": "NCT03104413", "trial_name": "MOTIVATE",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 12, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w pure Induction P1 RISA IV vs PBO",
    },
    {
        "unit_id": "INSPIRE_S1_PBO", "nct": "NCT03398148", "trial_name": "INSPIRE (Substudy 1)",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 12, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG002", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w pure Induction S1P1 RISA IV vs PBO",
    },
    {
        "unit_id": "INSPIRE_S2_PBO", "nct": "NCT03398148", "trial_name": "INSPIRE (Substudy 2)",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 12, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG010"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG009"], "primary_pool": True, "notes": "12w pure Induction S2P1 RISA 1200mg IV vs PBO",
    },
    {
        "unit_id": "LUCENT1_PBO", "nct": "NCT03518086", "trial_name": "LUCENT-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 12, "exp_drug": "mirikizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG003"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000", "EG002"], "primary_pool": True, "notes": "12w pure Induction MIRI 300mg IV vs PBO",
    },
    {
        "unit_id": "LUCENT2_PBO", "nct": "NCT03524092", "trial_name": "LUCENT-2",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Ulcerative Colitis",
        "weeks": 40, "exp_drug": "mirikizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001", "EG004"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000", "EG003"], "primary_pool": True, "notes": "40w Randomized Maint MIRI SC vs PBO",
    },
    {
        "unit_id": "VIVID1_PBO", "nct": "NCT03926130", "trial_name": "VIVID-1",
        "comparison_type": "PBO_CONTROLLED", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 52, "exp_drug": "mirikizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002"], "ctrl_drug": "placebo", "ctrl_class": "Placebo",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "52w MIRI vs PBO (W12 rescue separated in EG001)",
    },

    # === F. ACTIVE-BIOLOGIC COMPARATOR RCTs (vs Ustekinumab or Adalimumab) ===
    {
        "unit_id": "CLEAR_UST", "nct": "NCT02074982", "trial_name": "CLEAR",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 52, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "52w SEC vs UST",
    },
    {
        "unit_id": "CLARITY_UST", "nct": "NCT02826603", "trial_name": "CLARITY",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 52, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "52w SEC vs UST",
    },
    {
        "unit_id": "IXORA-S_IND_UST", "nct": "NCT02561806", "trial_name": "IXORA-S (Induction)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG001"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "12w Ind IXE vs UST",
    },
    {
        "unit_id": "AMAGINE2_UST", "nct": "NCT01708603", "trial_name": "AMAGINE-2 (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "brodalumab", "exp_class": "IL-17", "exp_subclass": "IL-17RA",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "12w Ind BRO vs UST",
    },
    {
        "unit_id": "AMAGINE3_UST", "nct": "NCT01708629", "trial_name": "AMAGINE-3 (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 12, "exp_drug": "brodalumab", "exp_class": "IL-17", "exp_subclass": "IL-17RA",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG003"], "primary_pool": True, "notes": "12w Ind BRO vs UST",
    },
    {
        "unit_id": "BE_VIVID_UST", "nct": "NCT03370133", "trial_name": "BE VIVID (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "16w Initial BKZ vs UST",
    },
    {
        "unit_id": "UltIMMa1_UST", "nct": "NCT02684370", "trial_name": "UltIMMa-1 (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "16w Part A RISA vs UST",
    },
    {
        "unit_id": "UltIMMa2_UST", "nct": "NCT02684357", "trial_name": "UltIMMa-2 (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "16w Part A RISA vs UST",
    },
    {
        "unit_id": "GALAXI2_UST", "nct": "NCT03466411", "trial_name": "GALAXI-2 (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 48, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG006", "EG007"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG008"], "primary_pool": True, "notes": "48w GUS vs UST",
    },
    {
        "unit_id": "GALAXI3_UST", "nct": "NCT03466411", "trial_name": "GALAXI-3 (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 48, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG011", "EG012"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG013"], "primary_pool": True, "notes": "48w GUS vs UST",
    },
    {
        "unit_id": "VIVID1_UST", "nct": "NCT03926130", "trial_name": "VIVID-1 (vs UST)",
        "comparison_type": "ACTIVE_VS_UST", "setting": "IBD", "disease": "Crohn's Disease",
        "weeks": 52, "exp_drug": "mirikizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG002"], "ctrl_drug": "ustekinumab", "ctrl_class": "IL-12/23",
        "ctrl_groups": ["EG003"], "primary_pool": True, "notes": "52w MIRI vs UST",
    },
    {
        "unit_id": "EXCEED1_ADA", "nct": "NCT02745080", "trial_name": "EXCEED 1",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 52, "exp_drug": "secukinumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG000"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "52w SEC vs ADA",
    },
    {
        "unit_id": "BE_SURE_ADA", "nct": "NCT03412747", "trial_name": "BE SURE",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 24, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG000", "EG001"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "24w BKZ vs ADA",
    },
    {
        "unit_id": "BE_OPTIMAL_ADA", "nct": "NCT03895203", "trial_name": "BE OPTIMAL (vs ADA)",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 16, "exp_drug": "bimekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A/F",
        "exp_groups": ["EG001"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "16w DBP BKZ vs ADA",
    },
    {
        "unit_id": "SPIRIT-P1_ADA", "nct": "NCT01695239", "trial_name": "SPIRIT-P1 (vs ADA)",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Psoriatic Arthritis",
        "weeks": 24, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "24w DB IXE vs ADA",
    },
    {
        "unit_id": "COAST-V_ADA", "nct": "NCT02696785", "trial_name": "COAST-V (vs ADA)",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Axial Spondyloarthritis",
        "weeks": 16, "exp_drug": "ixekizumab", "exp_class": "IL-17", "exp_subclass": "IL-17A",
        "exp_groups": ["EG002", "EG003"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG001"], "primary_pool": True, "notes": "16w Blinded IXE vs ADA",
    },
    {
        "unit_id": "VOYAGE1_ADA", "nct": "NCT02207231", "trial_name": "VOYAGE 1 (vs ADA)",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "16w PCP GUS vs ADA",
    },
    {
        "unit_id": "VOYAGE2_ADA", "nct": "NCT02207244", "trial_name": "VOYAGE 2 (vs ADA)",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "guselkumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG002"], "primary_pool": True, "notes": "16w PCP GUS vs ADA",
    },
    {
        "unit_id": "IMMvent_ADA", "nct": "NCT02694523", "trial_name": "IMMvent",
        "comparison_type": "ACTIVE_VS_ADA", "setting": "Non-IBD", "disease": "Plaque Psoriasis",
        "weeks": 16, "exp_drug": "risankizumab", "exp_class": "IL-23", "exp_subclass": "IL-23p19",
        "exp_groups": ["EG001"], "ctrl_drug": "adalimumab", "ctrl_class": "TNFi",
        "ctrl_groups": ["EG000"], "primary_pool": True, "notes": "16w Part A RISA vs ADA",
    },
]

# Pure 12-week IBD induction trials (zero Week 12/16 rescue censoring)
PURE_12W_IBD_UNITS = {
    "QUASAR_IS1_PBO", "QUASAR_IS2_PBO", "ADVANCE_PBO", "MOTIVATE_PBO",
    "INSPIRE_S1_PBO", "INSPIRE_S2_PBO", "LUCENT1_PBO",
}

# ---------------------------------------------------------------------------
# Prespecified MedDRA PT Baskets (strictly separated into SAE vs OtherAE)
# ---------------------------------------------------------------------------
CANDIDA_FUNGAL_RE = re.compile(
    r"(?:candid|vulvovaginal mycotic|oral fungal|fungal skin|fungal infection|"
    r"\btinea\b|body tinea|tinea |onychomycos|dermatophyt|aspergill|pityriasis versicolor|"
    r"lower respiratory tract infection fungal|cryptococc|histoplasm|pneumocystis|mycosis)",
    re.I,
)
CANDIDA_STRICT_RE = re.compile(
    r"(?:candid|vulvovaginal mycotic|oral fungal)",
    re.I,
)
IBD_INCLUDE_RE = re.compile(
    r"^(?:crohn's disease|colitis ulcerative|inflammatory bowel disease|colitis|colitis erosive|colitis microscopic|proctitis)$",
    re.I,
)
IBD_STRICT_RE = re.compile(
    r"^(?:crohn's disease|colitis ulcerative|inflammatory bowel disease)$",
    re.I,
)
SIB_STRICT_RE = re.compile(
    r"(?:suicid|intentional self[- ]injur|self[- ]injurious|intentional overdose|self[- ]harm)",
    re.I,
)
PSYCH_SEVERE_RE = re.compile(
    r"(?:suicid|intentional self[- ]injur|self[- ]injurious|intentional overdose|self[- ]harm|"
    r"\bdepression\b|\bmajor depression\b|\bdepressive\b|\bbipolar\b|\bpsychotic\b|\bschizophren|"
    r"\bschizoaffective\b|\bpanic disorder\b|\bpanic attack\b|\bgeneralised anxiety\b|\banxiety disorder\b|\banxiety\b)",
    re.I,
)
HEPATO_INCLUDE_RE = re.compile(
    r"(?:drug[- ]induced liver injury|\bliver injury\b|hepatic failure|acute hepatic failure|"
    r"hepatocellular injury|\bhepatitis\b|\bhepatitis acute\b|hepatitis toxic|cholestatic hepatitis|"
    r"autoimmune hepatitis|\bcholestasis\b|\bjaundice\b|hepatic enzyme increased|"
    r"alanine aminotransferase|aspartate aminotransferase|transaminases increased|"
    r"liver function test|hepatic function abnormal|gamma-glutamyltransferase|"
    r"blood bilirubin increased|hyperbilirubinaemia)",
    re.I,
)
HEPATO_EXCLUDE_RE = re.compile(
    r"(?:hepatitis [abce]\b|viral hepatitis|cholesterol|cholesteatoma|delivery|"
    r"metastases|haemangioma|adenoma|mass|abscess|cirrhosis|steatosis|biopsy|alcoholic)",
    re.I,
)
MACE_INCLUDE_RE = re.compile(
    r"(?:myocardial infarction|acute coronary syndrome|coronary artery thrombosis|"
    r"coronary artery occlusion|cerebrovascular accident|ischaemic stroke|ischemic stroke|"
    r"cerebral infarction|thrombotic cerebral infarction|haemorrhagic stroke|hemorrhagic stroke|"
    r"haemorrhagic cerebral infarction|cerebral haemorrhage|subarachnoid haemorrhage|"
    r"intracranial haemorrhage|cardiac arrest|cardio-respiratory arrest|sudden cardiac death|"
    r"sudden death|cardiovascular death)",
    re.I,
)
MALIG_INCLUDE_RE = re.compile(
    r"(?:carcinoma|adenocarcinoma|melanoma|lymphoma|leukaem|leukem|sarcoma|myeloma|"
    r"neoplasm malignant|\bcancer\b|\bmalignant\b|glioblastoma|mycosis fungoides|sezary)",
    re.I,
)
MALIG_EXCLUDE_RE = re.compile(
    r"(?:benign|in situ benign|family history|screening|fear of|metastases to)",
    re.I,
)
NMSC_RE = re.compile(r"(?:basal cell carcinoma|squamous cell carcinoma of skin)", re.I)
INJ_SITE_INCLUDE_RE = re.compile(r"(?:injection site|infusion related|infusion site|administration site)", re.I)
INJ_SITE_EXCLUDE_RE = re.compile(r"(?:abscess|cellulitis|infection)", re.I)

# Basket definitions: (basket_id, label, event_source, match_fn)
BASKETS: list[tuple[str, str, str, Any]] = [
    (
        "CANDIDIASIS_FUNGAL_OTHER",
        "Mucocutaneous Candidiasis / Fungal (OtherAE)",
        "otherEvents",
        lambda term, soc: bool(CANDIDA_FUNGAL_RE.search(term)),
    ),
    (
        "CANDIDIASIS_STRICT_OTHER",
        "Candidiasis Strict (OtherAE)",
        "otherEvents",
        lambda term, soc: bool(CANDIDA_STRICT_RE.search(term)),
    ),
    (
        "CANDIDIASIS_FUNGAL_SAE",
        "Candidiasis / Invasive Fungal (SAE)",
        "seriousEvents",
        lambda term, soc: bool(CANDIDA_FUNGAL_RE.search(term)),
    ),
    (
        "IBD_SAE",
        "Inflammatory Bowel Disease (SAE)",
        "seriousEvents",
        lambda term, soc: bool(IBD_INCLUDE_RE.match(term.strip())),
    ),
    (
        "IBD_STRICT_SAE",
        "Confirmed CD / UC / IBD (SAE)",
        "seriousEvents",
        lambda term, soc: bool(IBD_STRICT_RE.match(term.strip())),
    ),
    (
        "SIB_STRICT_SAE",
        "Suicidal Ideation / Behavior (SAE)",
        "seriousEvents",
        lambda term, soc: bool(SIB_STRICT_RE.search(term)),
    ),
    (
        "PSYCH_SEVERE_SAE",
        "Severe Psychiatric / SIB (SAE)",
        "seriousEvents",
        lambda term, soc: bool(PSYCH_SEVERE_RE.search(term)) and "tympanic" not in term.lower(),
    ),
    (
        "HEPATOBILIARY_SAE",
        "Hepatobiliary / DILI (SAE)",
        "seriousEvents",
        lambda term, soc: bool(HEPATO_INCLUDE_RE.search(term)) and not bool(HEPATO_EXCLUDE_RE.search(term)),
    ),
    (
        "HEPATOBILIARY_OTHER",
        "Transaminase / LFT Elevation (OtherAE)",
        "otherEvents",
        lambda term, soc: bool(HEPATO_INCLUDE_RE.search(term)) and not bool(HEPATO_EXCLUDE_RE.search(term)),
    ),
    (
        "SERIOUS_INFECTION_SAE",
        "Serious Infections (SOC SAE)",
        "seriousEvents",
        lambda term, soc: soc.strip().lower() == "infections and infestations",
    ),
    (
        "MACE_SAE",
        "Major Adverse Cardiovascular Events (SAE)",
        "seriousEvents",
        lambda term, soc: bool(MACE_INCLUDE_RE.search(term)),
    ),
    (
        "MALIGNANCY_SAE",
        "Malignancy incl. NMSC (SAE)",
        "seriousEvents",
        lambda term, soc: bool(MALIG_INCLUDE_RE.search(term)) and not bool(MALIG_EXCLUDE_RE.search(term)),
    ),
    (
        "MALIGNANCY_EX_NMSC_SAE",
        "Malignancy excl. NMSC (SAE)",
        "seriousEvents",
        lambda term, soc: bool(MALIG_INCLUDE_RE.search(term))
        and not bool(MALIG_EXCLUDE_RE.search(term))
        and not bool(NMSC_RE.search(term)),
    ),
    (
        "INJECTION_SITE_OTHER",
        "Injection-Site Reactions (OtherAE)",
        "otherEvents",
        lambda term, soc: bool(INJ_SITE_INCLUDE_RE.search(term)) and not bool(INJ_SITE_EXCLUDE_RE.search(term)),
    ),
]


def fetch_study(nct: str) -> dict[str, Any]:
    fp = CACHE_DIR / f"{nct}.json"
    if fp.exists():
        return json.loads(fp.read_text(encoding="utf-8"))
    url = f"https://clinicaltrials.gov/api/v2/studies/{nct}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    fp.write_bytes(raw)
    time.sleep(0.15)
    return json.loads(raw.decode("utf-8"))


def extract_arm_basket_bounds(
    ae_mod: dict[str, Any],
    group_ids: list[str],
    event_source: str,
    match_fn: Any,
) -> tuple[int, int, int, list[str]]:
    """Return (N_at_risk, LB, UB, matched_pts) across merged group_ids.

    For each individual arm g in group_ids:
      LB_g = max_{t in basket} n_{g,t}
      UB_g = min(N_g, sum_{t in basket} n_{g,t})
    Since distinct randomized dose arms (e.g., 150 mg vs 300 mg) contain disjoint patients,
    arm-level LB_g and UB_g sum cleanly across disjoint dose arms:
      N_total = sum_g N_g, LB_total = sum_g LB_g, UB_total = sum_g UB_g.
    Invariant guaranteed: 0 <= LB_total <= UB_total <= N_total.
    """
    eg_map = {g["id"]: g for g in ae_mod.get("eventGroups", [])}
    events = ae_mod.get(event_source, [])
    risk_key = "seriousNumAtRisk" if event_source == "seriousEvents" else "otherNumAtRisk"

    n_total = 0
    lb_total = 0
    ub_total = 0
    matched_pts_set: set[str] = set()

    for gid in group_ids:
        if gid not in eg_map:
            raise KeyError(f"Group {gid} missing from eventGroups")
        g_info = eg_map[gid]
        n_g = int(g_info.get(risk_key) or g_info.get("seriousNumAtRisk") or g_info.get("otherNumAtRisk") or 0)
        n_total += n_g

        pt_counts: list[int] = []
        for ev in events:
            term = (ev.get("term") or "").strip()
            soc = (ev.get("organSystem") or "").strip()
            if not match_fn(term, soc):
                continue
            for st in ev.get("stats", []):
                if st.get("groupId") == gid:
                    aff = int(st.get("numAffected") or 0)
                    if aff > 0:
                        pt_counts.append(aff)
                        matched_pts_set.add(term.lower())
                    break

        lb_g = max(pt_counts) if pt_counts else 0
        ub_g = min(n_g, sum(pt_counts))
        if lb_g > n_g:
            lb_g = n_g
        assert 0 <= lb_g <= ub_g <= n_g, f"Bound violation in {gid}: {lb_g}, {ub_g}, {n_g}"
        lb_total += lb_g
        ub_total += ub_g

    assert 0 <= lb_total <= ub_total <= n_total
    return n_total, lb_total, ub_total, sorted(matched_pts_set)


def yusuf_peto_meta(tables: list[tuple[int, int, int, int]]) -> dict[str, float]:
    """Compute Yusuf-Peto fixed-effect OR, Mantel-Haenszel OR, and DerSimonian-Laird OR.

    Each tuple in tables is (a, n1, c, n2) where:
      a = events in experimental arm, n1 = at-risk in experimental arm
      c = events in comparator arm,   n2 = at-risk in comparator arm
    """
    # Filter informative trials (at least 1 event in either arm, and not all events in both arms)
    valid = [(a, n1, c, n2) for (a, n1, c, n2) in tables if n1 > 0 and n2 > 0]
    informative = [(a, n1, c, n2) for (a, n1, c, n2) in valid if (a + c) > 0 and (a + c) < (n1 + n2)]

    k_total = len(valid)
    k_inf = len(informative)
    sum_a = sum(t[0] for t in valid)
    sum_n1 = sum(t[1] for t in valid)
    sum_c = sum(t[2] for t in valid)
    sum_n2 = sum(t[3] for t in valid)

    res: dict[str, float] = {
        "k_trials": float(k_total),
        "k_informative": float(k_inf),
        "exp_events": float(sum_a),
        "exp_n": float(sum_n1),
        "ctrl_events": float(sum_c),
        "ctrl_n": float(sum_n2),
        "exp_rate_pct": (100.0 * sum_a / sum_n1) if sum_n1 > 0 else np.nan,
        "ctrl_rate_pct": (100.0 * sum_c / sum_n2) if sum_n2 > 0 else np.nan,
        "peto_or": np.nan, "peto_ci_lo": np.nan, "peto_ci_hi": np.nan,
        "peto_log_or": np.nan, "peto_se": np.nan, "peto_p": np.nan,
        "mh_or": np.nan, "mh_ci_lo": np.nan, "mh_ci_hi": np.nan, "mh_p": np.nan,
        "dl_or": np.nan, "dl_ci_lo": np.nan, "dl_ci_hi": np.nan, "dl_p": np.nan,
        "Q_within": np.nan, "I2_pct": np.nan, "tau2": np.nan,
        "fisher_p_pooled": np.nan,
    }

    if sum_n1 > 0 and sum_n2 > 0:
        _, fp = stats.fisher_exact([[sum_a, sum_n1 - sum_a], [sum_c, sum_n2 - sum_c]])
        res["fisher_p_pooled"] = float(fp)

    if k_inf == 0:
        return res

    # --- 1. Yusuf-Peto ---
    O_minus_E = 0.0
    V_sum = 0.0
    peto_log_ors: list[float] = []
    peto_vars: list[float] = []
    for a, n1, c, n2 in informative:
        N = n1 + n2
        m1 = a + c
        m0 = N - m1
        E = n1 * m1 / N
        V = (n1 * n2 * m1 * m0) / (N * N * (N - 1)) if N > 1 else 0.0
        if V > 0:
            O_minus_E += (a - E)
            V_sum += V
            peto_log_ors.append((a - E) / V)
            peto_vars.append(1.0 / V)

    if V_sum > 0:
        log_or_p = O_minus_E / V_sum
        se_p = math.sqrt(1.0 / V_sum)
        z_p = log_or_p / se_p
        p_p = float(2.0 * stats.norm.sf(abs(z_p)))
        res["peto_log_or"] = log_or_p
        res["peto_se"] = se_p
        res["peto_or"] = math.exp(log_or_p)
        res["peto_ci_lo"] = math.exp(log_or_p - 1.96 * se_p)
        res["peto_ci_hi"] = math.exp(log_or_p + 1.96 * se_p)
        res["peto_p"] = p_p

    # --- 2. Mantel-Haenszel (Robins-Breslow-Greenland SE, 0.5 CC only if zero cell for MH or DL) ---
    num_mh = 0.0
    den_mh = 0.0
    P_sum = Q_sum = R_sum = S_sum = 0.0
    for a, n1, c, n2 in informative:
        b = n1 - a
        d = n2 - c
        N = n1 + n2
        # Uncorrected MH numerator/denominator
        num_mh += (a * d) / N
        den_mh += (b * c) / N
        R_i = (a * d) / N
        S_i = (b * c) / N
        P_i = (a + d) / N
        Q_i = (b + c) / N
        P_sum += P_i * R_i
        Q_sum += P_i * S_i + Q_i * R_i
        R_sum += R_i
        S_sum += S_i

    if num_mh > 0 and den_mh > 0:
        mh_or = num_mh / den_mh
        # Robins-Breslow-Greenland variance of log(OR_MH)
        var_mh = (
            P_sum / (2.0 * R_sum * R_sum)
            + Q_sum / (2.0 * R_sum * S_sum)
            + sum(((n1 - a + c) / (n1 + n2)) * ((n1 - a) * c / (n1 + n2)) for a, n1, c, n2 in informative)
            / (2.0 * S_sum * S_sum)
        )
        if var_mh > 0:
            se_mh = math.sqrt(var_mh)
            log_mh = math.log(mh_or)
            res["mh_or"] = mh_or
            res["mh_ci_lo"] = math.exp(log_mh - 1.96 * se_mh)
            res["mh_ci_hi"] = math.exp(log_mh + 1.96 * se_mh)
            res["mh_p"] = float(2.0 * stats.norm.sf(abs(log_mh / se_mh)))
    else:
        # Fallback 0.5 continuity correction when one pooled arm has 0 events across all trials
        num_cc = den_cc = 0.0
        for a, n1, c, n2 in informative:
            aa, bb, cc, dd = a + 0.5, (n1 - a) + 0.5, c + 0.5, (n2 - c) + 0.5
            NN = aa + bb + cc + dd
            num_cc += (aa * dd) / NN
            den_cc += (bb * cc) / NN
        if num_cc > 0 and den_cc > 0:
            res["mh_or"] = num_cc / den_cc

    # --- 3. DerSimonian-Laird Random-Effects (with 0.5 continuity correction on zero cells) ---
    yi_list: list[float] = []
    vi_list: list[float] = []
    for a, n1, c, n2 in informative:
        b = n1 - a
        d = n2 - c
        if a == 0 or b == 0 or c == 0 or d == 0:
            aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        else:
            aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        yi = math.log((aa * dd) / (bb * cc))
        vi = 1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd
        yi_list.append(yi)
        vi_list.append(vi)

    if yi_list:
        yi_arr = np.array(yi_list, dtype=float)
        vi_arr = np.array(vi_list, dtype=float)
        wi = 1.0 / vi_arr
        theta_fe = float(np.sum(wi * yi_arr) / np.sum(wi))
        Q = float(np.sum(wi * (yi_arr - theta_fe) ** 2))
        df = len(yi_arr) - 1
        if df > 0:
            C_val = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
            tau2 = max(0.0, (Q - df) / C_val) if C_val > 0 else 0.0
            i2 = max(0.0, 100.0 * (Q - df) / Q) if Q > 0 else 0.0
        else:
            tau2 = 0.0
            i2 = 0.0
        wi_re = 1.0 / (vi_arr + tau2)
        theta_dl = float(np.sum(wi_re * yi_arr) / np.sum(wi_re))
        se_dl = math.sqrt(1.0 / float(np.sum(wi_re)))
        res["dl_or"] = math.exp(theta_dl)
        res["dl_ci_lo"] = math.exp(theta_dl - 1.96 * se_dl)
        res["dl_ci_hi"] = math.exp(theta_dl + 1.96 * se_dl)
        res["dl_p"] = float(2.0 * stats.norm.sf(abs(theta_dl / se_dl)))
        res["Q_within"] = Q
        res["I2_pct"] = i2
        res["tau2"] = tau2

    return res


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.array(pvals, dtype=float)
    q = np.full_like(arr, np.nan)
    valid_idx = np.where(~np.isnan(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return q.tolist()
    order = valid_idx[np.argsort(arr[valid_idx])]
    ranked_p = arr[order]
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked_p[i] * m / (i + 1)
        running_min = min(running_min, val)
        adj[i] = min(1.0, running_min)
    q[order] = adj
    return q.tolist()


def cochran_q_between(log_or1: float, se1: float, log_or2: float, se2: float) -> tuple[float, float]:
    if any(math.isnan(x) or x <= 0 for x in (se1, se2)) or math.isnan(log_or1) or math.isnan(log_or2):
        return np.nan, np.nan
    v1 = se1 * se1
    v2 = se2 * se2
    Q_b = ((log_or1 - log_or2) ** 2) / (v1 + v2)
    p_b = float(stats.chi2.sf(Q_b, df=1))
    return float(Q_b), p_b


def main() -> None:
    print(f"[Pillar 1] Processing {len(TRIAL_UNITS)} randomized trial comparison units across ClinicalTrials.gov API v2...")

    # Cache / fetch unique NCTs
    unique_ncts = sorted({u["nct"] for u in TRIAL_UNITS})
    studies: dict[str, dict[str, Any]] = {}
    for nct in unique_ncts:
        studies[nct] = fetch_study(nct)
    print(f"[Pillar 1] Loaded {len(studies)} unique posted Phase 3/4 RCTs.")

    meta_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for u in TRIAL_UNITS:
        study = studies[u["nct"]]
        prot = study["protocolSection"]
        idm = prot["identificationModule"]
        stm = prot["statusModule"]
        ae = study["resultsSection"]["adverseEventsModule"]
        eg_map = {g["id"]: g for g in ae.get("eventGroups", [])}

        exp_n = sum(int(eg_map[g].get("seriousNumAtRisk") or 0) for g in u["exp_groups"])
        ctrl_n = sum(int(eg_map[g].get("seriousNumAtRisk") or 0) for g in u["ctrl_groups"])
        exp_any_sae = sum(int(eg_map[g].get("seriousNumAffected") or 0) for g in u["exp_groups"])
        ctrl_any_sae = sum(int(eg_map[g].get("seriousNumAffected") or 0) for g in u["ctrl_groups"])
        freq_thresh = ae.get("frequencyThreshold")

        meta_rows.append(
            {
                "unit_id": u["unit_id"],
                "nct_id": u["nct"],
                "trial_name": u["trial_name"],
                "comparison_type": u["comparison_type"],
                "setting": u["setting"],
                "disease": u["disease"],
                "matched_weeks": u["weeks"],
                "primary_pool": u["primary_pool"],
                "exp_drug": u["exp_drug"],
                "exp_class": u["exp_class"],
                "exp_subclass": u["exp_subclass"],
                "exp_groups": ";".join(u["exp_groups"]),
                "exp_n": exp_n,
                "exp_any_sae": exp_any_sae,
                "ctrl_drug": u["ctrl_drug"],
                "ctrl_class": u["ctrl_class"],
                "ctrl_groups": ";".join(u["ctrl_groups"]),
                "ctrl_n": ctrl_n,
                "ctrl_any_sae": ctrl_any_sae,
                "other_ae_freq_threshold_pct": freq_thresh,
                "results_first_post_date": (stm.get("resultsFirstPostDateStruct") or {}).get("date", ""),
                "official_acronym": idm.get("acronym", ""),
                "notes": u["notes"],
            }
        )

        for b_id, b_label, ev_src, match_fn in BASKETS:
            en, e_lb, e_ub, e_pts = extract_arm_basket_bounds(ae, u["exp_groups"], ev_src, match_fn)
            cn, c_lb, c_ub, c_pts = extract_arm_basket_bounds(ae, u["ctrl_groups"], ev_src, match_fn)
            all_pts = sorted(set(e_pts) | set(c_pts))
            event_rows.append(
                {
                    "unit_id": u["unit_id"],
                    "nct_id": u["nct"],
                    "trial_name": u["trial_name"],
                    "comparison_type": u["comparison_type"],
                    "setting": u["setting"],
                    "disease": u["disease"],
                    "matched_weeks": u["weeks"],
                    "primary_pool": u["primary_pool"],
                    "exp_drug": u["exp_drug"],
                    "exp_class": u["exp_class"],
                    "exp_subclass": u["exp_subclass"],
                    "ctrl_drug": u["ctrl_drug"],
                    "ctrl_class": u["ctrl_class"],
                    "basket_id": b_id,
                    "basket_label": b_label,
                    "event_source": ev_src,
                    "exp_n": en,
                    "exp_lb": e_lb,
                    "exp_ub": e_ub,
                    "ctrl_n": cn,
                    "ctrl_lb": c_lb,
                    "ctrl_ub": c_ub,
                    "matched_pts": "; ".join(all_pts),
                }
            )

    meta_df = pd.DataFrame(meta_rows)
    ev_df = pd.DataFrame(event_rows)

    meta_df.to_csv(ROOT / "ctgov_il17_il23_trial_metadata.csv", index=False)
    ev_df.to_csv(ROOT / "ctgov_il17_il23_events.csv", index=False)
    print(f"[Pillar 1] Saved metadata ({len(meta_df)} units) and event rows ({len(ev_df)} rows).")

    # -----------------------------------------------------------------------
    # Build Prespecified Meta-Analysis Strata
    # -----------------------------------------------------------------------
    strata_defs: list[tuple[str, str, pd.Series, str]] = [
        # (stratum_id, family_for_fdr, boolean_mask_on_ev_df, bound_col: 'ub' or 'lb')
        # 1. Direct H2H IL-17 vs IL-23
        ("H2H_IL17_vs_IL23_Primary_UB", "H2H_Primary", ev_df["comparison_type"] == "H2H_IL17_vs_IL23", "ub"),
        ("H2H_IL17_vs_IL23_Primary_LB", "H2H_Sens", ev_df["comparison_type"] == "H2H_IL17_vs_IL23", "lb"),
        ("H2H_IL17_vs_IL23_InclOASIS2Maint_UB", "H2H_Sens", ev_df["comparison_type"].isin(["H2H_IL17_vs_IL23", "H2H_IL17_vs_IL23_SENS"]), "ub"),
        # 2. Direct H2H Dual IL-17A/F vs IL-17A (BE RADIANT)
        ("H2H_BKZ_vs_SEC_W16_UB", "H2H_BKZ", ev_df["comparison_type"] == "H2H_IL17AF_vs_IL17A", "ub"),
        ("H2H_BKZ_vs_SEC_W48_UB", "H2H_BKZ_Sens", ev_df["comparison_type"] == "H2H_IL17AF_vs_IL17A_SENS", "ub"),
        # 3. Placebo-Controlled Class Strata (Zero shared placebo arms!)
        ("PBO_IL17_All_NonIBD_UB", "PBO_Class", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-17"), "ub"),
        ("PBO_IL17_All_NonIBD_LB", "PBO_Class_LB", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-17"), "lb"),
        ("PBO_IL23_All_UB", "PBO_Class", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-23"), "ub"),
        ("PBO_IL23_All_LB", "PBO_Class_LB", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-23"), "lb"),
        ("PBO_IL23_NonIBD_UB", "PBO_Setting", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-23") & (ev_df["setting"] == "Non-IBD"), "ub"),
        ("PBO_IL23_NonIBD_LB", "PBO_Setting_LB", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-23") & (ev_df["setting"] == "Non-IBD"), "lb"),
        ("PBO_IL23_IBD_All_UB", "PBO_Setting", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-23") & (ev_df["setting"] == "IBD"), "ub"),
        ("PBO_IL23_IBD_All_LB", "PBO_Setting_LB", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_class"] == "IL-23") & (ev_df["setting"] == "IBD"), "lb"),
        ("PBO_IL23_IBD_Pure12w_UB", "PBO_IBD_Sens", ev_df["unit_id"].isin(PURE_12W_IBD_UNITS), "ub"),
        # 4. IL-17 Mechanistic Subclasses vs Placebo
        ("PBO_IL17AF_Bimekizumab_UB", "PBO_Subclass", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_subclass"] == "IL-17A/F"), "ub"),
        ("PBO_IL17A_SecIxe_UB", "PBO_Subclass", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_subclass"] == "IL-17A"), "ub"),
        ("PBO_IL17RA_Brodalumab_UB", "PBO_Subclass", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_subclass"] == "IL-17RA"), "ub"),
        ("PBO_IL17A_RA_Combined_UB", "PBO_Subclass", (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_subclass"].isin(["IL-17A", "IL-17RA"])), "ub"),
        # 5. Individual Drug vs Placebo (strictly primary_pool == True; zero shared placebo arms)
        ("PBO_DRUG_secukinumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "secukinumab"), "ub"),
        ("PBO_DRUG_ixekizumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "ixekizumab"), "ub"),
        ("PBO_DRUG_brodalumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "brodalumab"), "ub"),
        ("PBO_DRUG_bimekizumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "bimekizumab"), "ub"),
        ("PBO_DRUG_guselkumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "guselkumab"), "ub"),
        ("PBO_DRUG_guselkumab_LB", "PBO_Drug_Sens", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "guselkumab"), "lb"),
        ("PBO_DRUG_risankizumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "risankizumab"), "ub"),
        ("PBO_DRUG_tildrakizumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "tildrakizumab"), "ub"),
        ("PBO_DRUG_mirikizumab_UB", "PBO_Drug", (ev_df["primary_pool"] == True) & (ev_df["comparison_type"] == "PBO_CONTROLLED") & (ev_df["exp_drug"] == "mirikizumab"), "ub"),
        # 6. Active-Biologic Comparator Strata (vs Ustekinumab & vs Adalimumab)
        ("ACTIVE_IL17_vs_UST_UB", "Active_Comp", (ev_df["comparison_type"] == "ACTIVE_VS_UST") & (ev_df["exp_class"] == "IL-17"), "ub"),
        ("ACTIVE_IL23_vs_UST_UB", "Active_Comp", (ev_df["comparison_type"] == "ACTIVE_VS_UST") & (ev_df["exp_class"] == "IL-23"), "ub"),
        ("ACTIVE_IL17_vs_ADA_UB", "Active_Comp", (ev_df["comparison_type"] == "ACTIVE_VS_ADA") & (ev_df["exp_class"] == "IL-17"), "ub"),
        ("ACTIVE_IL23_vs_ADA_UB", "Active_Comp", (ev_df["comparison_type"] == "ACTIVE_VS_ADA") & (ev_df["exp_class"] == "IL-23"), "ub"),
    ]

    summary_rows: list[dict[str, Any]] = []
    for stratum_id, fdr_fam, mask, bound_kind in strata_defs:
        sub_all = ev_df[mask]
        exp_col = f"exp_{bound_kind}"
        ctrl_col = f"ctrl_{bound_kind}"
        for b_id, b_label, ev_src, _ in BASKETS:
            sub = sub_all[sub_all["basket_id"] == b_id]
            tables = [
                (int(r[exp_col]), int(r["exp_n"]), int(r[ctrl_col]), int(r["ctrl_n"]))
                for _, r in sub.iterrows()
            ]
            # Also store opposite bound total events for transparent [LB-UB] display
            exp_lb_sum = int(sub["exp_lb"].sum())
            exp_ub_sum = int(sub["exp_ub"].sum())
            ctrl_lb_sum = int(sub["ctrl_lb"].sum())
            ctrl_ub_sum = int(sub["ctrl_ub"].sum())

            mres = yusuf_peto_meta(tables)
            row = {
                "stratum_id": stratum_id,
                "fdr_family": fdr_fam,
                "bound_used": bound_kind.upper(),
                "basket_id": b_id,
                "basket_label": b_label,
                "event_source": ev_src,
                "exp_lb_sum": exp_lb_sum,
                "exp_ub_sum": exp_ub_sum,
                "ctrl_lb_sum": ctrl_lb_sum,
                "ctrl_ub_sum": ctrl_ub_sum,
            }
            row.update(mres)
            summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)

    # Apply Benjamini-Hochberg FDR within each (stratum_id) across the 8 primary baskets (and separately across all 14 baskets)
    sum_df["peto_q_bh_stratum"] = np.nan
    for sid, grp in sum_df.groupby("stratum_id"):
        qs = bh_fdr(grp["peto_p"].tolist())
        sum_df.loc[grp.index, "peto_q_bh_stratum"] = qs

    sum_df.to_csv(ROOT / "ctgov_il17_il23_meta_summary.csv", index=False)
    print(f"[Pillar 1] Saved meta-analysis summary ({len(sum_df)} rows).")

    # Print key headline tables for live verification
    key_baskets = [
        "CANDIDIASIS_FUNGAL_OTHER", "CANDIDIASIS_STRICT_OTHER", "CANDIDIASIS_FUNGAL_SAE",
        "IBD_SAE", "IBD_STRICT_SAE", "SIB_STRICT_SAE", "PSYCH_SEVERE_SAE",
        "HEPATOBILIARY_SAE", "HEPATOBILIARY_OTHER",
        "SERIOUS_INFECTION_SAE", "MACE_SAE", "MALIGNANCY_SAE", "INJECTION_SITE_OTHER",
    ]
    for sid in [
        "H2H_IL17_vs_IL23_Primary_UB",
        "H2H_BKZ_vs_SEC_W16_UB",
        "H2H_BKZ_vs_SEC_W48_UB",
        "PBO_IL17_All_NonIBD_UB",
        "PBO_IL23_NonIBD_UB",
        "PBO_IL23_IBD_All_UB",
        "PBO_IL17AF_Bimekizumab_UB",
        "PBO_IL17A_SecIxe_UB",
        "PBO_IL17RA_Brodalumab_UB",
    ]:
        print(f"\n=== {sid} ===")
        sub = sum_df[(sum_df["stratum_id"] == sid) & (sum_df["basket_id"].isin(key_baskets))]
        for _, r in sub.iterrows():
            or_s = f"{r['peto_or']:.2f} ({r['peto_ci_lo']:.2f}-{r['peto_ci_hi']:.2f})" if not pd.isna(r["peto_or"]) else "NA"
            p_s = f"{r['peto_p']:.2e}" if not pd.isna(r["peto_p"]) else "NA"
            q_s = f"{r['peto_q_bh_stratum']:.2e}" if not pd.isna(r["peto_q_bh_stratum"]) else "NA"
            print(
                f"  {r['basket_id']:25s} | k={int(r['k_informative']):2d}/{int(r['k_trials']):2d} | "
                f"Exp={int(r['exp_events']):4d}[{int(r['exp_lb_sum'])}-{int(r['exp_ub_sum'])}]/{int(r['exp_n']):5d} ({r['exp_rate_pct']:5.2f}%) vs "
                f"Ctrl={int(r['ctrl_events']):4d}[{int(r['ctrl_lb_sum'])}-{int(r['ctrl_ub_sum'])}]/{int(r['ctrl_n']):5d} ({r['ctrl_rate_pct']:5.2f}%) | "
                f"Peto OR={or_s:18s} | p={p_s:9s} | q={q_s}"
            )


if __name__ == "__main__":
    main()
