#!/usr/bin/env python3
"""Pillar 2: Live Open Targets Platform GraphQL v4 FAERS Disproportionality (LLR)
and ChEMBL Entity/Synonym Collision Audit Across 8 IL-17 / IL-23 p19 Biologics
Plus 2 Active Reference Biologics (Ustekinumab, Adalimumab).

Design & Integrity Rules:
- Zero api.fda.gov calls; 100% live-queried from https://api.platform.opentargets.org/api/v4/graphql.
- Full pagination across all significant FAERS LLR rows per drug (cached in .cache/opentargets/).
- Explicit error handling: distinguishes empty/NOT_FOUND records (0 rows, e.g., mirikizumab reporting lag)
  from transport/HTTP/GraphQL errors (which raise RuntimeError).
- Audits ChEMBL synonyms, tradeNames, and childMolecules for cross-drug generic-name collisions.
- Classifies every significant FAERS LLR row into Indication/Administrative Confounding vs
  Organ/Class Toxicity across prespecified clinical domains.
- Outputs:
    opentargets_il17_il23_faers_llr.csv
    opentargets_il17_il23_domain_summary.csv
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "opentargets"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
USER_AGENT = "AcademicPharmacovigilanceResearch/1.0 (mailto:jacob.michael.bailey@gmail.com)"

# All 8 FDA-approved IL-17 & IL-23 p19 biologics + 2 active biologic comparators
# Note: Ustekinumab verified live as CHEMBL1201835 (CHEMBL1201836 is ofatumumab).
DRUG_PANEL: list[dict[str, str]] = [
    {"drug": "secukinumab",   "chembl_id": "CHEMBL1743068", "drug_class": "IL-17",    "subclass": "IL-17A",    "role": "Primary"},
    {"drug": "ixekizumab",    "chembl_id": "CHEMBL1743034", "drug_class": "IL-17",    "subclass": "IL-17A",    "role": "Primary"},
    {"drug": "brodalumab",    "chembl_id": "CHEMBL1742996", "drug_class": "IL-17",    "subclass": "IL-17RA",   "role": "Primary"},
    {"drug": "bimekizumab",   "chembl_id": "CHEMBL4297700", "drug_class": "IL-17",    "subclass": "IL-17A/F",  "role": "Primary"},
    {"drug": "guselkumab",    "chembl_id": "CHEMBL2364648", "drug_class": "IL-23",    "subclass": "IL-23p19",  "role": "Primary"},
    {"drug": "risankizumab",  "chembl_id": "CHEMBL3990029", "drug_class": "IL-23",    "subclass": "IL-23p19",  "role": "Primary"},
    {"drug": "tildrakizumab", "chembl_id": "CHEMBL2108681", "drug_class": "IL-23",    "subclass": "IL-23p19",  "role": "Primary"},
    {"drug": "mirikizumab",   "chembl_id": "CHEMBL3990014", "drug_class": "IL-23",    "subclass": "IL-23p19",  "role": "Primary"},
    {"drug": "ustekinumab",   "chembl_id": "CHEMBL1201835", "drug_class": "IL-12/23", "subclass": "IL-12/23p40", "role": "Reference"},
    {"drug": "adalimumab",    "chembl_id": "CHEMBL1201580", "drug_class": "TNFi",     "subclass": "TNF-alpha", "role": "Reference"},
]

OTHER_BIOLOGIC_NAMES = {
    "secukinumab", "ixekizumab", "brodalumab", "bimekizumab",
    "guselkumab", "risankizumab", "tildrakizumab", "mirikizumab",
    "ustekinumab", "adalimumab", "etanercept", "infliximab",
    "golimumab", "certolizumab", "ofatumumab", "dupilumab",
}

DRUG_META_QUERY = """
query DrugMeta($chemblId: String!) {
  drug(chemblId: $chemblId) {
    id
    name
    drugType
    maximumClinicalStage
    synonyms { label source }
    tradeNames { label source }
    childMolecules { id name }
    adverseEvents(page: {index: 0, size: 100}) {
      count
      criticalValue
      rows { name count logLR meddraCode }
    }
  }
}
"""

DRUG_AE_PAGE_QUERY = """
query DrugAEPage($chemblId: String!, $index: Int!, $size: Int!) {
  drug(chemblId: $chemblId) {
    id
    adverseEvents(page: {index: $index, size: $size}) {
      count
      criticalValue
      rows { name count logLR meddraCode }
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
        if exc.code == 404 or "NOT_FOUND" in err_text:
            return {"data": None, "status": "NOT_FOUND"}
        raise RuntimeError(f"Open Targets HTTP {exc.code}: {err_text[:400]}") from exc
    except Exception as exc:
        raise RuntimeError(f"Open Targets transport error: {exc}") from exc

    if body.get("errors"):
        msg = str(body["errors"])
        if "NOT_FOUND" in msg:
            return {"data": None, "status": "NOT_FOUND"}
        raise RuntimeError(f"Open Targets GraphQL error: {msg[:400]}")
    return body


def fetch_drug_full(chembl_id: str) -> dict[str, Any]:
    fp = CACHE_DIR / f"drug_{chembl_id}.json"
    if fp.exists():
        return json.loads(fp.read_text(encoding="utf-8"))

    first = ot_graphql(DRUG_META_QUERY, {"chemblId": chembl_id})
    drug = (first.get("data") or {}).get("drug")
    if drug is None:
        raise RuntimeError(f"Drug {chembl_id} returned null/NOT_FOUND from Open Targets")

    ae = drug.get("adverseEvents") or {"count": 0, "criticalValue": 0.0, "rows": []}
    total_count = int(ae.get("count") or 0)
    rows = list(ae.get("rows") or [])
    page_idx = 1
    while len(rows) < total_count:
        nxt = ot_graphql(DRUG_AE_PAGE_QUERY, {"chemblId": chembl_id, "index": page_idx, "size": 100})
        nxt_rows = (((nxt.get("data") or {}).get("drug") or {}).get("adverseEvents") or {}).get("rows") or []
        if not nxt_rows:
            break
        rows.extend(nxt_rows)
        page_idx += 1
        time.sleep(0.1)

    ae["rows"] = rows
    drug["adverseEvents"] = ae
    fp.write_text(json.dumps(drug, indent=2), encoding="utf-8")
    time.sleep(0.15)
    return drug


def audit_synonyms(drug_name: str, synonyms: list[dict[str, str]]) -> dict[str, Any]:
    own_lower = drug_name.lower().strip()
    cross_drug_hits: list[str] = []
    class_level_hits: list[str] = []
    short_abbrev_hits: list[str] = []

    for s in synonyms:
        lbl = (s.get("label") or "").strip()
        src = (s.get("source") or "").strip()
        low = lbl.lower()
        for other in OTHER_BIOLOGIC_NAMES:
            if other != own_lower and re.search(rf"\b{re.escape(other)}\b", low):
                cross_drug_hits.append(f"{lbl}[{src}]")
        if any(k in low for k in ("anti-il-", "anti-tnf", "tnfi")):
            class_level_hits.append(f"{lbl}[{src}]")
        if len(low) <= 4 and src == "AACT":
            short_abbrev_hits.append(f"{lbl}[{src}]")

    return {
        "n_synonyms": len(synonyms),
        "cross_drug_collision_count": len(cross_drug_hits),
        "cross_drug_collisions": "; ".join(sorted(set(cross_drug_hits))),
        "class_level_synonyms": "; ".join(sorted(set(class_level_hits))),
        "short_aact_abbrevs": "; ".join(sorted(set(short_abbrev_hits))),
    }


# ---------------------------------------------------------------------------
# Deterministic Row-Level FAERS Classification Rules
# ---------------------------------------------------------------------------
def classify_faers_term(term: str, drug_name: str) -> tuple[str, str]:
    """Return (broad_class, domain) for a MedDRA Preferred Term.

    broad_class in {"INDICATION_OR_ADMIN_CONFOUNDING", "ORGAN_OR_CLASS_TOXICITY"}
    """
    t = term.strip().lower()

    # 1. Product / Device / Access / Efficacy / Administrative Confounding
    if any(
        k in t
        for k in (
            "product dose omission", "product availability", "product distribution",
            "product leakage", "drug delivery system", "needle issue", "syringe issue",
            "device defective", "insurance issue", "therapy interrupted", "treatment failure",
            "therapeutic product effect", "therapeutic response", "drug intolerance",
            "paternal exposure during pregnancy", "drug interaction", "loss of personal independence",
        )
    ):
        return "INDICATION_OR_ADMIN_CONFOUNDING", "Device / Access / Efficacy / Admin"

    # 2. Underlying Immune-Mediated Disease / Indication Confounding
    if t in {
        "psoriasis", "pustular psoriasis", "erythrodermic psoriasis", "palmoplantar pustulosis",
        "skin plaque", "skin exfoliation", "psoriatic arthropathy", "ankylosing spondylitis",
        "axial spondyloarthritis", "hidradenitis", "rheumatoid arthritis", "arthralgia",
        "arthritis", "oligoarthritis", "arthropathy", "dactylitis", "enthesopathy",
        "joint swelling", "swollen joint count increased", "musculoskeletal stiffness",
        "synovitis", "hand deformity", "condition aggravated", "pain", "pain in extremity",
        "anti-cyclic citrullinated peptide antibody positive", "rheumatoid factor positive",
        "pityriasis rubra pilaris", "pyoderma gangrenosum",
    }:
        return "INDICATION_OR_ADMIN_CONFOUNDING", "Indication / Underlying Disease"

    # Crohn's disease / intestinal resection / stoma creation on IBD-approved biologics (ADA, UST, RISA)
    if t in {"crohn's disease", "stoma creation", "intestinal resection"} and drug_name.lower() in {
        "adalimumab", "ustekinumab", "risankizumab", "guselkumab", "mirikizumab"
    }:
        return "INDICATION_OR_ADMIN_CONFOUNDING", "Indication / Underlying IBD"

    # 3. Organ / Class Toxicity Domains
    if any(k in t for k in ("candid", "fungal", "mycotic", "tinea")):
        return "ORGAN_OR_CLASS_TOXICITY", "Candidiasis / Fungal"

    if any(k in t for k in ("crohn", "colitis", "inflammatory bowel")):
        return "ORGAN_OR_CLASS_TOXICITY", "IBD (Non-Indication)"

    if any(k in t for k in ("suicid", "depression", "despair", "self-injur", "anxiety", "psychiatric")):
        return "ORGAN_OR_CLASS_TOXICITY", "Psychiatric / SIB"

    if any(k in t for k in ("hepatic", "liver", "transaminase", "aminotransferase", "bilirubin", "jaundice")) and "alcoholic" not in t:
        return "ORGAN_OR_CLASS_TOXICITY", "Hepatobiliary / DILI"

    if any(k in t for k in ("injection site", "infusion related")):
        return "ORGAN_OR_CLASS_TOXICITY", "Injection-Site / Infusion"

    if any(k in t for k in ("lymphoma", "carcinoma", "melanoma", "cancer", "malignan", "leukaem", "sarcoma")):
        return "ORGAN_OR_CLASS_TOXICITY", "Lymphoma / Malignancy"

    if any(
        k in t
        for k in (
            "infection", "pneumonia", "cellulitis", "sinusitis", "nasopharyngitis",
            "covid-19", "sars-cov-2", "herpes", "botryomycosis", "balanoposthitis",
            "folliculitis", "sepsis", "tuberculosis", "west nile", "helicobacter",
        )
    ):
        return "ORGAN_OR_CLASS_TOXICITY", "Serious / Opportunistic / Other Infection"

    if any(
        k in t
        for k in (
            "dermatitis", "eczema", "pruritus", "hypersensitivity", "pemphigus",
            "parakeratosis", "acne", "alopecia", "glossodynia", "oropharyngeal pain",
            "pharyngeal erythema", "systemic lupus", "collagen-vascular", "wound",
        )
    ):
        return "ORGAN_OR_CLASS_TOXICITY", "Cutaneous / Hypersensitivity / Autoimmune"

    return "ORGAN_OR_CLASS_TOXICITY", "Other Organ / Systemic"


def main() -> None:
    print("[Pillar 2] Querying Open Targets Platform GraphQL v4 FAERS LLR & synonym graph across 10 biologics...")

    llr_rows: list[dict[str, Any]] = []
    domain_summary_rows: list[dict[str, Any]] = []

    for spec in DRUG_PANEL:
        cid = spec["chembl_id"]
        drug_data = fetch_drug_full(cid)
        ot_name = drug_data["name"]
        # Defensive name verification
        assert ot_name.lower() == spec["drug"].lower(), f"ChEMBL mismatch: {cid} returned {ot_name}, expected {spec['drug']}"

        ae = drug_data["adverseEvents"]
        n_rows = int(ae["count"])
        crit_val = float(ae["criticalValue"])
        rows = ae["rows"]
        assert len(rows) == n_rows, f"Pagination mismatch for {ot_name}: fetched {len(rows)} != count {n_rows}"

        syn_audit = audit_synonyms(ot_name, drug_data.get("synonyms") or [])
        trade_names = "; ".join(sorted({t["label"] for t in (drug_data.get("tradeNames") or [])}))
        children = "; ".join(f"{c['id']}:{c['name']}" for c in (drug_data.get("childMolecules") or []))

        if n_rows == 0:
            # Record transparent zero-row entry in summary (e.g., mirikizumab reporting lag)
            domain_summary_rows.append(
                {
                    "drug": spec["drug"],
                    "chembl_id": cid,
                    "drug_class": spec["drug_class"],
                    "subclass": spec["subclass"],
                    "role": spec["role"],
                    "total_sig_rows": 0,
                    "critical_llr": crit_val,
                    "broad_class": "NO_SIGNIFICANT_ROWS",
                    "domain": "Reporting Lag / Zero Significant LLR Rows",
                    "domain_row_count": 0,
                    "domain_pct_of_rows": 0.0,
                    "domain_report_sum": 0,
                    "max_llr": 0.0,
                    "top_term": "",
                    "cross_drug_collision_count": syn_audit["cross_drug_collision_count"],
                    "cross_drug_collisions": syn_audit["cross_drug_collisions"],
                    "class_level_synonyms": syn_audit["class_level_synonyms"],
                    "short_aact_abbrevs": syn_audit["short_aact_abbrevs"],
                }
            )
            continue

        drug_rows_local: list[dict[str, Any]] = []
        for rank, r in enumerate(rows, 1):
            term = r["name"]
            broad, domain = classify_faers_term(term, spec["drug"])
            rec = {
                "drug": spec["drug"],
                "chembl_id": cid,
                "ot_canonical_name": ot_name,
                "drug_class": spec["drug_class"],
                "subclass": spec["subclass"],
                "role": spec["role"],
                "rank_within_drug": rank,
                "total_sig_rows": n_rows,
                "critical_llr": crit_val,
                "meddra_pt": term,
                "meddra_code": r.get("meddraCode") or "",
                "faers_report_count": int(r["count"]),
                "log_lr": float(r["logLR"]),
                "llr_to_crit_ratio": float(r["logLR"]) / crit_val if crit_val > 0 else 0.0,
                "broad_class": broad,
                "domain": domain,
                "trade_names": trade_names,
                "child_molecules": children,
                "n_synonyms": syn_audit["n_synonyms"],
                "cross_drug_collision_count": syn_audit["cross_drug_collision_count"],
                "cross_drug_collisions": syn_audit["cross_drug_collisions"],
                "class_level_synonyms": syn_audit["class_level_synonyms"],
                "short_aact_abbrevs": syn_audit["short_aact_abbrevs"],
            }
            llr_rows.append(rec)
            drug_rows_local.append(rec)

        df_loc = pd.DataFrame(drug_rows_local)
        for (broad, dom), grp in df_loc.groupby(["broad_class", "domain"]):
            top_r = grp.sort_values("log_lr", ascending=False).iloc[0]
            domain_summary_rows.append(
                {
                    "drug": spec["drug"],
                    "chembl_id": cid,
                    "drug_class": spec["drug_class"],
                    "subclass": spec["subclass"],
                    "role": spec["role"],
                    "total_sig_rows": n_rows,
                    "critical_llr": crit_val,
                    "broad_class": broad,
                    "domain": dom,
                    "domain_row_count": int(len(grp)),
                    "domain_pct_of_rows": round(100.0 * len(grp) / n_rows, 2),
                    "domain_report_sum": int(grp["faers_report_count"].sum()),
                    "max_llr": round(float(grp["log_lr"].max()), 2),
                    "top_term": str(top_r["meddra_pt"]),
                    "cross_drug_collision_count": syn_audit["cross_drug_collision_count"],
                    "cross_drug_collisions": syn_audit["cross_drug_collisions"],
                    "class_level_synonyms": syn_audit["class_level_synonyms"],
                    "short_aact_abbrevs": syn_audit["short_aact_abbrevs"],
                }
            )

    llr_df = pd.DataFrame(llr_rows)
    dom_df = pd.DataFrame(domain_summary_rows)

    llr_df.to_csv(ROOT / "opentargets_il17_il23_faers_llr.csv", index=False)
    dom_df.to_csv(ROOT / "opentargets_il17_il23_domain_summary.csv", index=False)

    print(f"[Pillar 2] Saved {len(llr_df)} significant FAERS LLR rows across 10 biologics.")
    print("\n=== PER-DRUG FAERS LLR SUMMARY & CONFOUNDING PROPORTION ===")
    for spec in DRUG_PANEL:
        d = spec["drug"]
        sub = llr_df[llr_df["drug"] == d]
        if sub.empty:
            print(f"  {d:14s} ({spec['drug_class']:8s}) | rows= 0 | crit=   0.00 | Reporting lag / 0 significant rows")
            continue
        tot = len(sub)
        crit = sub["critical_llr"].iloc[0]
        conf = int((sub["broad_class"] == "INDICATION_OR_ADMIN_CONFOUNDING").sum())
        tox = int((sub["broad_class"] == "ORGAN_OR_CLASS_TOXICITY").sum())
        coll = sub["cross_drug_collisions"].iloc[0]
        cls_s = sub["class_level_synonyms"].iloc[0]
        dom_str = ", ".join(
            f"{dom}:{cnt}"
            for dom, cnt in sub[sub["broad_class"] == "ORGAN_OR_CLASS_TOXICITY"]["domain"].value_counts().items()
        )
        print(
            f"  {d:14s} ({spec['drug_class']:8s}) | rows={tot:2d} | crit={crit:7.2f} | "
            f"Conf={conf:2d} ({100*conf/tot:4.1f}%) | Tox={tox:2d} ({100*tox/tot:4.1f}%) | "
            f"ToxDomains=[{dom_str}]"
        )
        if coll or cls_s:
            print(f"      SYNONYM AUDIT: cross_drug=[{coll}] | class_level=[{cls_s}]")


if __name__ == "__main__":
    main()
