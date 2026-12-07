#!/usr/bin/env python3
"""Pillar 4: Live NIH DailyMed REST + HL7 SPL XML v2 FDA Prescribing Information Audit
Across Latest 2026 Originator Labels for All 8 IL-17 / IL-23 p19 Biologics + Ustekinumab.

Design & Integrity Rules:
- 100% live-queried from https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/<setid>.xml
  (cached in .cache/dailymed/).
- Strictly scopes every domain match to official HL7 SPL LOINC sections:
    * 34066-1: Boxed Warning
    * 34070-3: Section 4 Contraindications
    * 43685-7: Section 5 Warnings and Precautions (plus exact subsection titles)
    * 34084-4: Section 6 Adverse Reactions
- Audits 6 clinical safety domains across all 9 biologics:
    1. Suicidal Ideation & Behavior (SIB) + REMS
    2. Inflammatory Bowel Disease (IBD)
    3. Mucocutaneous Candidiasis / Fungal Infections
    4. Hepatotoxicity / DILI / LFT Monitoring (distinguishing All-Indication vs IBD-Restricted)
    5. Serious Infections & Pre-Treatment TB Screening (imperative vs discretionary)
    6. Eczematous Eruptions & Hypersensitivity
- Captures exact setid, effectiveTime, and verbatim text snippets for every label claim.
- Output: dailymed_label_audit_il17_il23.csv
"""

from __future__ import annotations

import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "dailymed"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "AcademicPharmacovigilanceResearch/1.0 (mailto:jacob.michael.bailey@gmail.com)"
HL7_NS = {"hl7": "urn:hl7-org:v3"}

# Verified 2026 originator FDA SPL setids from DailyMed REST v2
ORIGINATOR_LABELS: list[dict[str, str]] = [
    {"drug": "secukinumab",   "brand": "COSENTYX", "drug_class": "IL-17",    "subclass": "IL-17A",     "setid": "77c4b13e-7df3-42d4-81db-3d0cddb7f67a"},
    {"drug": "ixekizumab",    "brand": "TALTZ",    "drug_class": "IL-17",    "subclass": "IL-17A",     "setid": "ac96658a-d7dc-4c7c-8928-2adcdf4318b2"},
    {"drug": "brodalumab",    "brand": "SILIQ",    "drug_class": "IL-17",    "subclass": "IL-17RA",    "setid": "1a550c33-456a-4833-814e-8591aea7c688"},
    {"drug": "bimekizumab",   "brand": "BIMZELX",  "drug_class": "IL-17",    "subclass": "IL-17A/F",   "setid": "26b88358-871f-4c80-9d80-b2fb16477f81"},
    {"drug": "guselkumab",    "brand": "TREMFYA",  "drug_class": "IL-23",    "subclass": "IL-23p19",   "setid": "1e6dc9ae-1c4c-42d9-87aa-c315ecc51b56"},
    {"drug": "risankizumab",  "brand": "SKYRIZI",  "drug_class": "IL-23",    "subclass": "IL-23p19",   "setid": "7148c8eb-b39e-e20a-6494-a6df82392858"},
    {"drug": "tildrakizumab", "brand": "ILUMYA",   "drug_class": "IL-23",    "subclass": "IL-23p19",   "setid": "c6a322bb-51b9-4f0e-8642-62a9682ffcde"},
    {"drug": "mirikizumab",   "brand": "OMVOH",    "drug_class": "IL-23",    "subclass": "IL-23p19",   "setid": "472cbe04-263e-433d-9a0f-58c1b50b715a"},
    {"drug": "ustekinumab",   "brand": "STELARA",  "drug_class": "IL-12/23", "subclass": "IL-12/23p40","setid": "c77a9664-e3bb-4023-b400-127aa53bca2b"},
]


def fetch_spl_xml(setid: str) -> bytes:
    fp = CACHE_DIR / f"{setid}.xml"
    if fp.exists():
        return fp.read_bytes()
    url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read()
    fp.write_bytes(raw)
    time.sleep(0.2)
    return raw


def clean_ws(text: str) -> str:
    return " ".join(text.split())


def extract_snippet(text: str, pattern: str, radius: int = 135) -> str:
    m = re.search(pattern, text, re.I)
    if not m:
        return ""
    start = max(0, m.start() - 40)
    end = min(len(text), m.end() + radius)
    return clean_ws(text[start:end])


def get_loinc_sections(root: ET.Element) -> dict[str, dict[str, Any]]:
    """Extract full cleaned text and subsection titles for key LOINC section codes."""
    target_codes = {"34066-1", "34067-9", "34070-3", "43685-7", "34084-4"}
    out: dict[str, dict[str, Any]] = {c: {"text": "", "subsections": []} for c in target_codes}

    for sec in root.findall(".//hl7:section", HL7_NS):
        c_el = sec.find("hl7:code", HL7_NS)
        if c_el is None:
            continue
        code = c_el.attrib.get("code", "")
        if code not in target_codes:
            continue
        full_txt = clean_ws("".join(sec.itertext()))
        if len(full_txt) > len(out[code]["text"]):
            subs: list[tuple[str, str]] = []
            for sub in sec.findall(".//hl7:section", HL7_NS):
                t_el = sub.find("hl7:title", HL7_NS)
                if t_el is not None:
                    title = clean_ws("".join(t_el.itertext()))
                    body = clean_ws("".join(sub.itertext()))
                    if title:
                        subs.append((title, body))
            out[code] = {"text": full_txt, "subsections": subs}
    return out


def find_sec5_subsection(subs: list[tuple[str, str]], pattern: str) -> tuple[str, str]:
    rx = re.compile(pattern, re.I)
    for title, body in subs:
        if rx.search(title):
            return title, body
    return "", ""


def audit_label(spec: dict[str, str]) -> dict[str, Any]:
    raw_xml = fetch_spl_xml(spec["setid"])
    root = ET.fromstring(raw_xml)
    eff_el = root.find(".//hl7:effectiveTime", HL7_NS)
    eff_raw = eff_el.attrib.get("value", "") if eff_el is not None else ""
    eff_iso = f"{eff_raw[:4]}-{eff_raw[4:6]}-{eff_raw[6:8]}" if len(eff_raw) >= 8 else eff_raw

    secs = get_loinc_sections(root)
    bw_txt = secs["34066-1"]["text"]
    ind_txt = secs["34067-9"]["text"]
    ci_txt = secs["34070-3"]["text"]
    s5_txt = secs["43685-7"]["text"]
    s5_subs = secs["43685-7"]["subsections"]
    s6_txt = secs["34084-4"]["text"]

    # 1. SIB & REMS
    sib_boxed = bool(re.search(r"suicid", bw_txt, re.I))
    sib_rems = bool(re.search(r"\bREMS\b", bw_txt + " " + s5_txt, re.I))
    sib_s5_title, sib_s5_body = find_sec5_subsection(s5_subs, r"suicid")
    sib_s5 = bool(sib_s5_title)
    sib_s6 = bool(re.search(r"suicid", s6_txt, re.I))
    if sib_boxed and sib_rems:
        sib_tier = "Boxed Warning + REMS + Sec 5"
    elif sib_s5:
        sib_tier = "Sec 5 Warning (No Boxed/REMS)"
    elif sib_s6:
        sib_tier = "Sec 6 Mention Only"
    else:
        sib_tier = "Absent"
    sib_snippet = extract_snippet(bw_txt if sib_boxed else (sib_s5_body or s6_txt), r"suicid")

    # 2. IBD
    ibd_ci = bool(re.search(r"crohn|inflammatory bowel|ulcerative colitis", ci_txt, re.I))
    ibd_s5_title, ibd_s5_body = find_sec5_subsection(s5_subs, r"inflammatory bowel|crohn")
    ibd_s5 = bool(ibd_s5_title)
    ibd_s6 = bool(re.search(r"inflammatory bowel|crohn's disease|crohn’s disease|ulcerative colitis", s6_txt, re.I))
    ibd_approved = bool(re.search(r"crohn|ulcerative colitis", ind_txt, re.I))
    if ibd_ci:
        ibd_tier = "Sec 4 Contraindication (CD) + Sec 5"
    elif ibd_s5:
        ibd_tier = "Sec 5 Warning"
    elif ibd_approved:
        ibd_tier = "Approved IBD Indication (No Warning)"
    else:
        ibd_tier = "Absent"
    ibd_snippet = extract_snippet(ci_txt if ibd_ci else (ibd_s5_body or ""), r"crohn|inflammatory bowel")

    # 3. Mucocutaneous Candidiasis / Fungal Infections
    # Scope Section 5 search strictly to the Infections subsection (plus any dedicated candidiasis/fungal
    # subsection) so unrelated hypersensitivity phrases (e.g., OMVOH Sec 5.1 "mucocutaneous erythema")
    # are excluded from candidiasis_in_sec5.
    inf_s5_title, inf_s5_body = find_sec5_subsection(s5_subs, r"infection")
    cand_s5_sub, cand_s5_body = find_sec5_subsection(s5_subs, r"candid|fungal")
    cand_s5_scope = " ".join(x for x in (cand_s5_body, inf_s5_body) if x).strip()
    cand_in_s5_inf = bool(re.search(r"candid|mucocutaneous|fungal", cand_s5_scope, re.I))
    cand_in_s5_explicit_candida = bool(re.search(r"candid", cand_s5_scope, re.I))
    cand_in_s6 = bool(re.search(r"candid", s6_txt, re.I))
    fungal_non_candida_in_s6 = bool(re.search(r"\btinea\b|dermatophyt|onychomycos|fungal", s6_txt, re.I)) and not cand_in_s6
    if cand_s5_sub:
        cand_tier = "Dedicated Sec 5 Subsection"
    elif cand_in_s5_inf and cand_in_s6:
        cand_tier = "Named in Sec 5 Infections + Sec 6"
    elif cand_in_s6:
        cand_tier = "Sec 6 Adverse Reactions Only"
    else:
        cand_tier = "Absent"

    if cand_in_s5_inf:
        s5_snip = extract_snippet(cand_s5_scope, r"candid|fungal")
        if cand_in_s6 and not cand_in_s5_explicit_candida:
            # e.g., STELARA Sec 5.1 cites generic fungal infections while Sec 6 cites vulvovaginal candidiasis
            s6_snip = extract_snippet(s6_txt, r"candid", radius=100)
            cand_snippet = f"Sec 5 Infections (generic fungal): {s5_snip} | Sec 6 (candidiasis): {s6_snip}"
        else:
            cand_snippet = s5_snip
    elif cand_in_s6:
        cand_snippet = extract_snippet(s6_txt, r"candid|fungal")
    elif fungal_non_candida_in_s6:
        # e.g., SKYRIZI Sec 6 lists tinea infections (1.1% vs 0.3%) without candidiasis
        cand_snippet = f"No candidiasis; Sec 6 tinea/non-Candida fungal only: {extract_snippet(s6_txt, r'tinea|fungal', radius=110)}"
    else:
        cand_snippet = ""

    # 4. Hepatotoxicity / DILI / LFT Monitoring
    hep_s5_title, hep_s5_body = find_sec5_subsection(s5_subs, r"hepatotox|liver")
    hep_s5 = bool(hep_s5_title)
    hep_s6 = bool(re.search(r"transaminase|aminotransferase|liver enzyme|hepatic|hepatotox|bilirubin", s6_txt, re.I))
    hep_lft_mandate = bool(
        re.search(
            r"evaluate\s+liver\s+enzymes|obtain\s+liver\s+enzymes|monitor\s+liver|test\s+liver\s+enzymes",
            hep_s5_body,
            re.I,
        )
    )
    # Determine exact hepatotoxicity monitoring scope & minimum induction window
    hep_ibd_scoped = bool(
        hep_s5 and (
            re.search(r"in patients with (?:ulcerative colitis|crohn|inflammatory bowel)|treatment of (?:ulcerative colitis|crohn|UC|CD)", hep_s5_body, re.I)
            or (ibd_approved and not re.search(r"plaque psoriasis|psoriatic arthritis", ind_txt, re.I))
        )
    )
    lft_win_m = re.search(r"at least (?:up to )?(\d+)\s+weeks", hep_s5_body, re.I)
    lft_window_weeks = int(lft_win_m.group(1)) if lft_win_m else 0
    if hep_s5 and hep_ibd_scoped:
        if re.search(r"if clinically indicated", hep_s5_body, re.I):
            hep_tier = f"Sec 5 + LFT Monitor (>={lft_window_weeks}w IBD; PRN PsO/PsA)"
        elif not re.search(r"plaque psoriasis|psoriatic arthritis", ind_txt, re.I):
            hep_tier = f"Sec 5 + LFT Monitor (>={lft_window_weeks}w; IBD-Only Drug)"
        else:
            hep_tier = f"Sec 5 + LFT Monitor (>={lft_window_weeks}w IBD Only)"
    elif hep_s5:
        hep_tier = "Sec 5 + LFT Monitor (All Indications)"
    elif hep_s6:
        hep_tier = "Sec 6 Lab Mention Only"
    else:
        hep_tier = "Absent"
    hep_snippet = extract_snippet(hep_s5_body if hep_s5 else s6_txt, r"liver|hepat|transaminase|drug-induced", radius=190)

    # 5. Serious Infections & Pre-Treatment TB Screening
    tb_s5_title, tb_s5_body = find_sec5_subsection(s5_subs, r"tuberculosis")
    tb_discretionary = bool(re.search(r"consider evaluating patients for tuberculosis", tb_s5_body, re.I))
    tb_imperative = bool(re.search(r"\bevaluate patients for (?:active or latent )?t(?:uberculosis|b)\b", tb_s5_body, re.I)) and not tb_discretionary
    if tb_discretionary:
        tb_tier = "Sec 5 Discretionary ('Consider evaluating')"
    elif tb_imperative:
        tb_tier = "Sec 5 Mandatory ('Evaluate prior to initiating')"
    else:
        tb_tier = "Absent"
    tb_snippet = extract_snippet(tb_s5_body, r"tuberculosis|tb", radius=150)

    # 6. Eczematous Eruptions & Hypersensitivity
    ecz_s5_title, ecz_s5_body = find_sec5_subsection(s5_subs, r"eczemat")
    ecz_s5 = bool(ecz_s5_title)
    ecz_s6 = bool(re.search(r"eczema|eczematous|atopic dermatitis|exfoliative", s6_txt, re.I))
    hyp_ci = bool(re.search(r"hypersensitivity", ci_txt, re.I))
    hyp_s5_title, _ = find_sec5_subsection(s5_subs, r"hypersensitivity")
    hyp_s5 = bool(hyp_s5_title)
    if ecz_s5:
        ecz_tier = "Dedicated Sec 5 Subsection"
    elif ecz_s6:
        ecz_tier = "Sec 6 Adverse Reactions Only"
    else:
        ecz_tier = "Absent"
    ecz_snippet = extract_snippet(ecz_s5_body if ecz_s5 else s6_txt, r"eczemat|eczema|atopic dermatitis")

    # Special legacy warnings (e.g. STELARA Malignancy, PRES, Noninfectious Pneumonia)
    malig_s5_title, _ = find_sec5_subsection(s5_subs, r"malignan")
    all_s5_titles = "; ".join(t for t, _ in s5_subs)

    return {
        "drug": spec["drug"],
        "brand": spec["brand"],
        "drug_class": spec["drug_class"],
        "subclass": spec["subclass"],
        "setid": spec["setid"],
        "effective_date": eff_iso,
        "ibd_approved_indication": ibd_approved,
        "has_boxed_warning": bool(bw_txt),
        "has_rems": sib_rems,
        "sec4_contraindications_none": clean_ws(ci_txt).lower().startswith("4 contraindications none"),
        "sib_tier": sib_tier,
        "sib_boxed": sib_boxed,
        "sib_sec5": sib_s5,
        "sib_sec6": sib_s6,
        "sib_snippet": sib_snippet,
        "ibd_tier": ibd_tier,
        "ibd_sec4_ci": ibd_ci,
        "ibd_sec5": ibd_s5,
        "ibd_snippet": ibd_snippet,
        "candidiasis_tier": cand_tier,
        "candidiasis_in_sec5": cand_in_s5_inf,
        "candidiasis_in_sec5_explicit_candida": cand_in_s5_explicit_candida,
        "candidiasis_in_sec6": cand_in_s6,
        "fungal_non_candida_in_sec6": fungal_non_candida_in_s6,
        "candidiasis_snippet": cand_snippet,
        "hepatotoxicity_tier": hep_tier,
        "hepatotoxicity_sec5": hep_s5,
        "hepatotoxicity_ibd_scoped": hep_ibd_scoped,
        "hepatotoxicity_lft_monitor": hep_lft_mandate,
        "hepatotoxicity_lft_min_weeks": lft_window_weeks,
        "hepatotoxicity_snippet": hep_snippet,
        "serious_infection_sec5": bool(inf_s5_title),
        "tb_screening_tier": tb_tier,
        "tb_snippet": tb_snippet,
        "eczema_tier": ecz_tier,
        "eczema_sec5": ecz_s5,
        "eczema_sec6": ecz_s6,
        "eczema_snippet": ecz_snippet,
        "hypersensitivity_sec4_ci": hyp_ci,
        "hypersensitivity_sec5": hyp_s5,
        "malignancy_sec5": bool(malig_s5_title),
        "all_sec5_subsections": all_s5_titles,
    }


def main() -> None:
    print("[Pillar 4] Auditing latest 2026 NIH DailyMed HL7 SPL XMLs across 9 biologics...")
    rows = [audit_label(spec) for spec in ORIGINATOR_LABELS]
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "dailymed_label_audit_il17_il23.csv", index=False)

    print(f"[Pillar 4] Saved {len(df)} audited 2026 originator FDA labels to dailymed_label_audit_il17_il23.csv\n")
    summary_cols = [
        "brand", "drug", "effective_date", "sib_tier", "ibd_tier",
        "candidiasis_tier", "hepatotoxicity_tier", "tb_screening_tier", "eczema_tier",
    ]
    print(df[summary_cols].to_string(index=False))

    print("\n=== VERBATIM LABEL EVIDENCE SNIPPETS ===")
    for _, r in df.iterrows():
        print(f"\n--- {r['brand']} ({r['drug']}) | setid={r['setid']} | eff={r['effective_date']} ---")
        print(f"  SIB   [{r['sib_tier']}]: {r['sib_snippet'][:210]}")
        print(f"  IBD   [{r['ibd_tier']}]: {r['ibd_snippet'][:210]}")
        print(f"  CAND  [{r['candidiasis_tier']}]: {r['candidiasis_snippet'][:210]}")
        print(f"  HEP   [{r['hepatotoxicity_tier']}]: {r['hepatotoxicity_snippet'][:230]}")
        print(f"  TB    [{r['tb_screening_tier']}]: {r['tb_snippet'][:210]}")
        print(f"  ECZ   [{r['eczema_tier']}]: {r['eczema_snippet'][:210]}")


if __name__ == "__main__":
    main()
