#!/usr/bin/env python3
"""Pillar 3: Formal Setting & Mechanistic Interaction Forensics + Live Open Targets
Platform GraphQL v4 Target-Safety & Human Genetic Matrix Across 10 IL-17 / IL-23 Pathway Loci.

Part A (il17_il23_setting_interactions.csv):
- Reads Pillar 1 tracked CSV (ctgov_il17_il23_meta_summary.csv).
- Computes formal Cochran Q_between (relative log-OR interaction) and exact two-sided Fisher
  rate-ratio / absolute risk difference (ARD, percentage points) / descriptive trial-duration NNH
  across prespecified class, subclass, and disease-setting contrasts (with BH FDR q-values).

Part B (il17_il23_target_safety_matrix.csv):
- Queries Open Targets Platform GraphQL v4 LIVE (cached in .cache/opentargets/) across 10 pathway loci:
  IL17A, IL17F, IL17RA, IL17RC, IL23A, IL12B, IL23R, IL12RB1, TRAF3IP2, RORC.
- Extracts gnomAD LOEUF, gnomAD pLI score (Open Targets geneticConstraint lof.score, saved as
  gnomad_pli_score), curated human safetyLiabilities, ortholog-verified (targetInModel) IMPC/MGI
  mousePhenotypes, and human genetic_association scores from the top-100 associatedDiseases
  keyword union for Chronic Mucocutaneous Candidiasis / Immunodeficiency (human_genetic_cmc_immuno_score:
  "candidiasis", "immunodeficiency 51", "immunodeficiency"; 0.00 denotes outside top-100 diseases),
  Inflammatory Bowel Disease (CD/UC/IBD), and Psoriasis/Spondyloarthritis.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "opentargets"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
USER_AGENT = "AcademicPharmacovigilanceResearch/1.0 (mailto:jacob.michael.bailey@gmail.com)"

TARGET_LOCI: list[dict[str, str]] = [
    {"symbol": "IL17A",    "ensembl_id": "ENSG00000112115", "axis": "IL-17 Ligand",       "drugged_by": "Secukinumab, Ixekizumab, Bimekizumab"},
    {"symbol": "IL17F",    "ensembl_id": "ENSG00000112116", "axis": "IL-17 Ligand",       "drugged_by": "Bimekizumab (dual IL-17A/F)"},
    {"symbol": "IL17RA",   "ensembl_id": "ENSG00000177663", "axis": "IL-17 Receptor",     "drugged_by": "Brodalumab"},
    {"symbol": "IL17RC",   "ensembl_id": "ENSG00000163702", "axis": "IL-17 Receptor",     "drugged_by": "Signaling co-receptor (IL-17A/F)"},
    {"symbol": "TRAF3IP2", "ensembl_id": "ENSG00000056972", "axis": "IL-17 Adaptor (ACT1)","drugged_by": "Downstream IL-17R adaptor"},
    {"symbol": "RORC",     "ensembl_id": "ENSG00000143365", "axis": "Th17 Master TF",     "drugged_by": "Investigational RORgt modulators"},
    {"symbol": "IL23A",    "ensembl_id": "ENSG00000110944", "axis": "IL-23 p19 Ligand",   "drugged_by": "Guselkumab, Risankizumab, Tildrakizumab, Mirikizumab"},
    {"symbol": "IL12B",    "ensembl_id": "ENSG00000113302", "axis": "IL-12/23 p40 Ligand","drugged_by": "Ustekinumab"},
    {"symbol": "IL23R",    "ensembl_id": "ENSG00000162594", "axis": "IL-23 Receptor",     "drugged_by": "Oral IL-23R peptides (investigational)"},
    {"symbol": "IL12RB1",  "ensembl_id": "ENSG00000096996", "axis": "IL-12/23 Co-Receptor","drugged_by": "Shared IL-12/IL-23 receptor subunit"},
]

TARGET_QUERY = """
query TargetForensics($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    approvedName
    geneticConstraint {
      constraintType
      oe
      oeLower
      oeUpper
      score
    }
    safetyLiabilities {
      event
      eventId
      datasource
      literature
      effects { direction dosing }
      biosamples { tissueLabel }
    }
    mousePhenotypes {
      targetInModel
      targetInModelMgiId
      modelPhenotypeId
      modelPhenotypeLabel
      modelPhenotypeClasses { label }
    }
    associatedDiseases(page: {index: 0, size: 100}) {
      count
      rows {
        disease { id name }
        score
        datatypeScores { id score }
      }
    }
  }
}
"""


def ot_graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    payload = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    req = urllib.request.Request(
        OT_GRAPHQL_URL,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Open Targets HTTP {exc.code}: {err_text[:400]}") from exc
    if body.get("errors"):
        raise RuntimeError(f"Open Targets GraphQL error: {body['errors']}")
    return body


def fetch_target(ensembl_id: str) -> dict[str, Any]:
    fp = CACHE_DIR / f"target_{ensembl_id}.json"
    if fp.exists():
        return json.loads(fp.read_text(encoding="utf-8"))
    body = ot_graphql(TARGET_QUERY, {"ensemblId": ensembl_id})
    tgt = (body.get("data") or {}).get("target")
    if tgt is None:
        raise RuntimeError(f"Target {ensembl_id} returned null from Open Targets")
    fp.write_text(json.dumps(tgt, indent=2), encoding="utf-8")
    time.sleep(0.15)
    return tgt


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


def build_setting_interactions() -> pd.DataFrame:
    sm = pd.read_csv(ROOT / "ctgov_il17_il23_meta_summary.csv")
    idx = sm.set_index(["stratum_id", "basket_id"])

    # Prespecified pairwise interaction contrasts: (contrast_id, group_label, stratum_A, stratum_B, baskets)
    baskets_core = [
        "CANDIDIASIS_FUNGAL_OTHER",
        "CANDIDIASIS_STRICT_OTHER",
        "IBD_SAE",
        "IBD_STRICT_SAE",
        "SIB_STRICT_SAE",
        "PSYCH_SEVERE_SAE",
        "HEPATOBILIARY_SAE",
        "HEPATOBILIARY_OTHER",
        "SERIOUS_INFECTION_SAE",
        "MACE_SAE",
        "MALIGNANCY_SAE",
        "INJECTION_SITE_OTHER",
    ]

    contrast_specs: list[tuple[str, str, str, str, list[str]]] = [
        ("IL17_vs_IL23_NonIBD_PBO", "Class Contrast (Non-IBD PBO)", "PBO_IL17_All_NonIBD_UB", "PBO_IL23_NonIBD_UB", baskets_core),
        ("IL17_NonIBD_vs_IL23_IBD_PBO", "Class x Setting Polarity (IL-17 Non-IBD vs IL-23 IBD)", "PBO_IL17_All_NonIBD_UB", "PBO_IL23_IBD_All_UB", baskets_core),
        ("IL17_NonIBD_vs_IL23_IBD_Pure12w", "Sensitivity: IL-17 Non-IBD vs IL-23 Pure-12w IBD", "PBO_IL17_All_NonIBD_UB", "PBO_IL23_IBD_Pure12w_UB", ["IBD_SAE", "SERIOUS_INFECTION_SAE", "HEPATOBILIARY_SAE", "HEPATOBILIARY_OTHER", "MACE_SAE"]),
        ("IL23_NonIBD_vs_IL23_IBD_PBO", "Setting Contrast Within IL-23 (Non-IBD vs IBD)", "PBO_IL23_NonIBD_UB", "PBO_IL23_IBD_All_UB", baskets_core),
        ("IL17AF_BKZ_vs_IL17A_SecIxe_PBO", "Subclass Contrast (Dual IL-17A/F vs IL-17A PBO)", "PBO_IL17AF_Bimekizumab_UB", "PBO_IL17A_SecIxe_UB", baskets_core),
        ("IL17AF_BKZ_vs_IL17A_RA_PBO", "Subclass Contrast (Dual IL-17A/F vs IL-17A/RA PBO)", "PBO_IL17AF_Bimekizumab_UB", "PBO_IL17A_RA_Combined_UB", baskets_core),
        ("IL17_vs_IL23_ActiveUST", "Active-Comparator Contrast (vs Ustekinumab)", "ACTIVE_IL17_vs_UST_UB", "ACTIVE_IL23_vs_UST_UB", baskets_core),
        ("IL17_vs_IL23_ActiveADA", "Active-Comparator Contrast (vs Adalimumab)", "ACTIVE_IL17_vs_ADA_UB", "ACTIVE_IL23_vs_ADA_UB", baskets_core),
        ("IL17_vs_IL23_NonIBD_PBO_LB_Sens", "Lower-Bound Sensitivity (Non-IBD PBO LB)", "PBO_IL17_All_NonIBD_LB", "PBO_IL23_NonIBD_LB", ["CANDIDIASIS_FUNGAL_OTHER", "IBD_SAE", "HEPATOBILIARY_OTHER", "SERIOUS_INFECTION_SAE", "INJECTION_SITE_OTHER"]),
    ]

    rows: list[dict[str, Any]] = []
    for cid, grp_lbl, sa, sb, b_list in contrast_specs:
        for b_id in b_list:
            ra = idx.loc[(sa, b_id)]
            rb = idx.loc[(sb, b_id)]

            # Relative interaction: Cochran Q_between on Yusuf-Peto log-ORs
            lor_a, se_a = float(ra["peto_log_or"]), float(ra["peto_se"])
            lor_b, se_b = float(rb["peto_log_or"]), float(rb["peto_se"])
            if not (math.isnan(lor_a) or math.isnan(lor_b) or math.isnan(se_a) or math.isnan(se_b) or se_a <= 0 or se_b <= 0):
                q_bet = ((lor_a - lor_b) ** 2) / (se_a ** 2 + se_b ** 2)
                p_qbet = float(stats.chi2.sf(q_bet, df=1))
                ror = math.exp(lor_a - lor_b)
                se_diff = math.sqrt(se_a ** 2 + se_b ** 2)
                ror_lo = math.exp((lor_a - lor_b) - 1.96 * se_diff)
                ror_hi = math.exp((lor_a - lor_b) + 1.96 * se_diff)
            else:
                q_bet = p_qbet = ror = ror_lo = ror_hi = np.nan

            # Descriptive absolute contrast between experimental arms A vs B
            ea, na = int(ra["exp_events"]), int(ra["exp_n"])
            eb, nb = int(rb["exp_events"]), int(rb["exp_n"])
            rate_a = 100.0 * ea / na if na > 0 else np.nan
            rate_b = 100.0 * eb / nb if nb > 0 else np.nan
            ard_pp = rate_a - rate_b if not (math.isnan(rate_a) or math.isnan(rate_b)) else np.nan
            nnh_desc = (100.0 / abs(ard_pp)) if (not math.isnan(ard_pp) and abs(ard_pp) > 1e-6) else np.nan
            _, fisher_p_abs = stats.fisher_exact([[ea, na - ea], [eb, nb - eb]])
            rate_ratio_abs = ((ea / na) / (eb / nb)) if (na > 0 and nb > 0 and eb > 0) else np.nan

            rows.append(
                {
                    "contrast_id": cid,
                    "contrast_group": grp_lbl,
                    "stratum_a": sa,
                    "stratum_b": sb,
                    "basket_id": b_id,
                    "basket_label": ra["basket_label"],
                    "a_exp_events": ea,
                    "a_exp_n": na,
                    "a_exp_rate_pct": round(rate_a, 4),
                    "a_peto_or": round(float(ra["peto_or"]), 4) if not pd.isna(ra["peto_or"]) else np.nan,
                    "a_peto_ci_lo": round(float(ra["peto_ci_lo"]), 4) if not pd.isna(ra["peto_ci_lo"]) else np.nan,
                    "a_peto_ci_hi": round(float(ra["peto_ci_hi"]), 4) if not pd.isna(ra["peto_ci_hi"]) else np.nan,
                    "b_exp_events": eb,
                    "b_exp_n": nb,
                    "b_exp_rate_pct": round(rate_b, 4),
                    "b_peto_or": round(float(rb["peto_or"]), 4) if not pd.isna(rb["peto_or"]) else np.nan,
                    "b_peto_ci_lo": round(float(rb["peto_ci_lo"]), 4) if not pd.isna(rb["peto_ci_lo"]) else np.nan,
                    "b_peto_ci_hi": round(float(rb["peto_ci_hi"]), 4) if not pd.isna(rb["peto_ci_hi"]) else np.nan,
                    "ratio_of_ors": round(ror, 4) if not math.isnan(ror) else np.nan,
                    "ror_ci_lo": round(ror_lo, 4) if not math.isnan(ror_lo) else np.nan,
                    "ror_ci_hi": round(ror_hi, 4) if not math.isnan(ror_hi) else np.nan,
                    "Q_between": round(q_bet, 4) if not math.isnan(q_bet) else np.nan,
                    "p_Q_between": p_qbet,
                    "abs_rate_ratio_exp_A_vs_B": round(rate_ratio_abs, 4) if not math.isnan(rate_ratio_abs) else np.nan,
                    "abs_ard_pp_A_minus_B": round(ard_pp, 4) if not math.isnan(ard_pp) else np.nan,
                    "descriptive_trial_duration_nnh": round(nnh_desc, 1) if not math.isnan(nnh_desc) else np.nan,
                    "fisher_p_abs_exp_A_vs_B": float(fisher_p_abs),
                }
            )

    # Also append direct head-to-head absolute risk differences & descriptive trial-duration NNH
    for h2h_sid, label in [
        ("H2H_IL17_vs_IL23_Primary_UB", "Direct H2H: IL-17 vs IL-23 (4 RCTs)"),
        ("H2H_BKZ_vs_SEC_W16_UB", "Direct H2H: Bimekizumab vs Secukinumab (BE RADIANT W16)"),
        ("H2H_BKZ_vs_SEC_W48_UB", "Direct H2H: Bimekizumab vs Secukinumab (BE RADIANT W48)"),
    ]:
        for b_id in baskets_core:
            r = idx.loc[(h2h_sid, b_id)]
            ea, na = int(r["exp_events"]), int(r["exp_n"])
            eb, nb = int(r["ctrl_events"]), int(r["ctrl_n"])
            ra_pct = 100.0 * ea / na if na > 0 else np.nan
            rb_pct = 100.0 * eb / nb if nb > 0 else np.nan
            ard_pp = ra_pct - rb_pct
            nnh_desc = (100.0 / abs(ard_pp)) if abs(ard_pp) > 1e-6 else np.nan
            _, fp = stats.fisher_exact([[ea, na - ea], [eb, nb - eb]])
            rr = ((ea / na) / (eb / nb)) if (eb > 0 and na > 0 and nb > 0) else np.nan
            rows.append(
                {
                    "contrast_id": f"DIRECT_{h2h_sid}",
                    "contrast_group": label,
                    "stratum_a": h2h_sid + "_EXP",
                    "stratum_b": h2h_sid + "_CTRL",
                    "basket_id": b_id,
                    "basket_label": r["basket_label"],
                    "a_exp_events": ea,
                    "a_exp_n": na,
                    "a_exp_rate_pct": round(ra_pct, 4),
                    "a_peto_or": round(float(r["peto_or"]), 4) if not pd.isna(r["peto_or"]) else np.nan,
                    "a_peto_ci_lo": round(float(r["peto_ci_lo"]), 4) if not pd.isna(r["peto_ci_lo"]) else np.nan,
                    "a_peto_ci_hi": round(float(r["peto_ci_hi"]), 4) if not pd.isna(r["peto_ci_hi"]) else np.nan,
                    "b_exp_events": eb,
                    "b_exp_n": nb,
                    "b_exp_rate_pct": round(rb_pct, 4),
                    "b_peto_or": 1.0,
                    "b_peto_ci_lo": np.nan,
                    "b_peto_ci_hi": np.nan,
                    "ratio_of_ors": round(float(r["peto_or"]), 4) if not pd.isna(r["peto_or"]) else np.nan,
                    "ror_ci_lo": round(float(r["peto_ci_lo"]), 4) if not pd.isna(r["peto_ci_lo"]) else np.nan,
                    "ror_ci_hi": round(float(r["peto_ci_hi"]), 4) if not pd.isna(r["peto_ci_hi"]) else np.nan,
                    "Q_between": np.nan,
                    "p_Q_between": float(r["peto_p"]) if not pd.isna(r["peto_p"]) else np.nan,
                    "abs_rate_ratio_exp_A_vs_B": round(rr, 4) if not math.isnan(rr) else np.nan,
                    "abs_ard_pp_A_minus_B": round(ard_pp, 4),
                    "descriptive_trial_duration_nnh": round(nnh_desc, 1) if not math.isnan(nnh_desc) else np.nan,
                    "fisher_p_abs_exp_A_vs_B": float(fp),
                }
            )

    df = pd.DataFrame(rows)
    df["q_bh_Q_between"] = np.nan
    df["q_bh_fisher_abs"] = np.nan
    for cid, grp in df.groupby("contrast_id"):
        df.loc[grp.index, "q_bh_Q_between"] = bh_fdr(grp["p_Q_between"].tolist())
        df.loc[grp.index, "q_bh_fisher_abs"] = bh_fdr(grp["fisher_p_abs_exp_A_vs_B"].tolist())

    df.to_csv(ROOT / "il17_il23_setting_interactions.csv", index=False)
    return df


def build_target_safety_matrix() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for spec in TARGET_LOCI:
        sym = spec["symbol"]
        eid = spec["ensembl_id"]
        t = fetch_target(eid)
        assert t["approvedSymbol"] == sym, f"Target mismatch: {eid} -> {t['approvedSymbol']}"

        # gnomAD LoF constraint
        gc_lof = [c for c in (t.get("geneticConstraint") or []) if c.get("constraintType") == "lof"]
        loeuf = float(gc_lof[0]["oeUpper"]) if gc_lof and gc_lof[0].get("oeUpper") is not None else np.nan
        lof_oe = float(gc_lof[0]["oe"]) if gc_lof and gc_lof[0].get("oe") is not None else np.nan
        lof_score = float(gc_lof[0]["score"]) if gc_lof and gc_lof[0].get("score") is not None else np.nan

        # Curated safety liabilities
        sls = t.get("safetyLiabilities") or []
        sl_summary = "; ".join(
            f"{s.get('event') or 'unspecified'} ({s.get('datasource')})"
            for s in sls
        )

        # Ortholog-filtered IMPC/MGI mouse phenotypes (strictly targetInModel matches ortholog symbol!)
        mps_all = t.get("mousePhenotypes") or []
        mps_orth = [m for m in mps_all if (m.get("targetInModel") or "").lower() == sym.lower()]
        classes_flat = [
            (c.get("label") or "").lower()
            for m in mps_orth
            for c in (m.get("modelPhenotypeClasses") or [])
        ]
        labels_lower = [(m.get("modelPhenotypeLabel") or "").lower() for m in mps_orth]

        n_immune_inf = sum(
            1 for m in mps_orth
            if any("immune" in (c.get("label") or "").lower() or "hematopoietic" in (c.get("label") or "").lower() for c in (m.get("modelPhenotypeClasses") or []))
            or any(k in (m.get("modelPhenotypeLabel") or "").lower() for k in ("infect", "fungal", "candid", "bacter", "cytokine", "t cell", "il-17", "neutrophil", "immune"))
        )
        n_gi_mucosal = sum(
            1 for m in mps_orth
            if any("digestive" in (c.get("label") or "").lower() for c in (m.get("modelPhenotypeClasses") or []))
            or any(k in (m.get("modelPhenotypeLabel") or "").lower() for k in ("colitis", "intestin", "colon", "bowel", "gut", "gastric", "mucosal"))
        )
        n_liver_metab = sum(
            1 for m in mps_orth
            if any("liver" in (c.get("label") or "").lower() or "homeostasis" in (c.get("label") or "").lower() for c in (m.get("modelPhenotypeClasses") or []))
            or any(k in (m.get("modelPhenotypeLabel") or "").lower() for k in ("liver", "hepat", "bilirubin", "transaminase", "aminotransferase"))
        )
        n_neuro_behav = sum(
            1 for m in mps_orth
            if any("behavior" in (c.get("label") or "").lower() or "nervous" in (c.get("label") or "").lower() for c in (m.get("modelPhenotypeClasses") or []))
        )
        sample_mp = "; ".join(sorted({m["modelPhenotypeLabel"] for m in mps_orth})[:6])

        # Human genetic_association scores for CMC/Immunodeficiency, IBD/CD/UC, and Psoriasis/SpA
        ad_rows = (t.get("associatedDiseases") or {}).get("rows") or []

        def best_genetic_score(keywords: tuple[str, ...]) -> tuple[float, str]:
            best_s = 0.0
            best_d = ""
            for r in ad_rows:
                dname = (r["disease"]["name"] or "")
                dlow = dname.lower()
                if any(k in dlow for k in keywords):
                    gscores = [ds["score"] for ds in r.get("datatypeScores", []) if ds["id"] == "genetic_association"]
                    gs = float(gscores[0]) if gscores else 0.0
                    if gs > best_s:
                        best_s = gs
                        best_d = dname
            return round(best_s, 4), best_d

        cmc_score, cmc_dis = best_genetic_score(("candidiasis", "immunodeficiency 51", "immunodeficiency"))
        ibd_score, ibd_dis = best_genetic_score(("inflammatory bowel disease", "crohn", "ulcerative colitis"))
        pso_score, pso_dis = best_genetic_score(("psoriasis", "psoriatic arthritis", "ankylosing spondylitis"))

        rows.append(
            {
                "symbol": sym,
                "ensembl_id": eid,
                "approved_name": t["approvedName"],
                "pathway_axis": spec["axis"],
                "drugged_by": spec["drugged_by"],
                "gnomad_loeuf": round(loeuf, 4) if not math.isnan(loeuf) else np.nan,
                "gnomad_lof_oe": round(lof_oe, 4) if not math.isnan(lof_oe) else np.nan,
                "gnomad_pli_score": round(lof_score, 4) if not math.isnan(lof_score) else np.nan,
                "n_curated_safety_liabilities": len(sls),
                "curated_safety_liabilities": sl_summary,
                "mouse_phenotypes_total_raw": len(mps_all),
                "mouse_phenotypes_ortholog_verified": len(mps_orth),
                "mouse_immune_infection_n": n_immune_inf,
                "mouse_gi_mucosal_n": n_gi_mucosal,
                "mouse_liver_metab_n": n_liver_metab,
                "mouse_neuro_behav_n": n_neuro_behav,
                "mouse_sample_phenotypes": sample_mp,
                "human_genetic_cmc_immuno_score": cmc_score,
                "human_genetic_cmc_immuno_disease": cmc_dis,
                "human_genetic_ibd_score": ibd_score,
                "human_genetic_ibd_disease": ibd_dis,
                "human_genetic_psoriasis_spa_score": pso_score,
                "human_genetic_psoriasis_spa_disease": pso_dis,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "il17_il23_target_safety_matrix.csv", index=False)
    return df


def main() -> None:
    print("[Pillar 3] Running setting/subclass interaction forensics and Open Targets 10-locus target-safety matrix...")
    inter_df = build_setting_interactions()
    tgt_df = build_target_safety_matrix()

    print(f"[Pillar 3] Saved {len(inter_df)} interaction rows and {len(tgt_df)} target-safety rows.")

    print("\n=== KEY SETTING & SUBCLASS INTERACTION HIGHLIGHTS ===")
    highlights = inter_df[
        (inter_df["p_Q_between"] < 0.05) | (inter_df["fisher_p_abs_exp_A_vs_B"] < 0.005)
    ].sort_values(["contrast_id", "basket_id"])
    for _, r in highlights.iterrows():
        print(
            f"  {r['contrast_id']:32s} | {r['basket_id']:24s} | "
            f"A={r['a_exp_rate_pct']:5.2f}% (OR {r['a_peto_or']}) vs B={r['b_exp_rate_pct']:5.2f}% (OR {r['b_peto_or']}) | "
            f"Q={r['Q_between']} (p={r['p_Q_between']:.2e}, q={r['q_bh_Q_between']:.2e}) | "
            f"ARD={r['abs_ard_pp_A_minus_B']:+.2f}pp (NNH={r['descriptive_trial_duration_nnh']}, p_fish={r['fisher_p_abs_exp_A_vs_B']:.2e})"
        )

    print("\n=== 10-LOCUS HUMAN GENETICS & MOUSE PHENOTYPE MATRIX ===")
    cols = [
        "symbol", "pathway_axis", "gnomad_loeuf", "n_curated_safety_liabilities",
        "mouse_phenotypes_ortholog_verified", "mouse_immune_infection_n", "mouse_gi_mucosal_n",
        "human_genetic_cmc_immuno_score", "human_genetic_ibd_score", "human_genetic_psoriasis_spa_score",
    ]
    print(tgt_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
