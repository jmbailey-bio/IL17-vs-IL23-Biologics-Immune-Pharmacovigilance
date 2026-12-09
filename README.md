# Comparative Pharmacovigilance and FDA Label Alignment of IL-17 Versus IL-23 Biologics Across Immune-Mediated Inflammatory Diseases

Not yet passed internal AI review.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24943469.svg)](https://doi.org/10.5281/zenodo.24943469)
[![Source and artifact checks](https://github.com/jmbailey-bio/IL17-vs-IL23-Biologics-Immune-Pharmacovigilance/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/IL17-vs-IL23-Biologics-Immune-Pharmacovigilance/actions/workflows/verify.yml)

**Author:** Jacob M. Bailey, Independent Researcher ([ORCID: 0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**DOI:** [10.5281/zenodo.24943469](https://doi.org/10.5281/zenodo.24943469)  
**Date:** December 7, 2026  
**License:** MIT  

> **Academic Scope Notice:** This repository contains a retrospective computational synthesis of publicly available clinical trial registries, post-marketing pharmacovigilance databases, human genetic resources, and FDA Structured Product Labeling XML documents. It is intended solely for academic and translational pharmacovigilance research and is not clinical advice or prescribing guidance.

---

## Study Overview & Key Quantitative Findings

This study integrates four 100% live-queried, unlimited public biomedical APIs across all eight FDA-approved IL-17 (secukinumab, ixekizumab, brodalumab, bimekizumab) and selective IL-23 p19 (guselkumab, risankizumab, tildrakizumab, mirikizumab) biologics, benchmarked against ustekinumab and adalimumab:

1. **Pillar 1 — Exposure-Matched ClinicalTrials.gov Phase 3/4 Registry Synthesis (`ctgov_il17_il23_safety_analysis.py`):**
   - **Cohort:** 55 unique posted Phase 3/4 RCTs contributing 76 exposure-matched randomized comparison units (48 primary placebo-controlled units, *N* = 30,390, with zero shared placebo arms across class or individual-drug `primary_pool` syntheses; 4 direct IL-17 vs IL-23 head-to-head psoriasis RCTs, *N* = 3,749; BE RADIANT bimekizumab vs secukinumab, *N* = 743; and 19 active-biologic comparator units vs ustekinumab/adalimumab, *N* = 12,752). Non-serious OtherAE tables reflect sponsor-selected reporting thresholds of 0%–5% across trials.
   - **Mucocutaneous Candidiasis Gradient:** IL-17 blockade increased candidiasis/fungal non-serious AEs versus placebo (1.48% vs 0.07%, Peto OR 3.69, 95% CI 2.54–5.38, MH OR 16.66, *p* = 9.89 × 10⁻¹²), centered on dual IL-17A/F inhibition with bimekizumab (5.66% vs 0.10%, Peto OR 3.88, MH OR 38.41). Causal confirmation came from direct head-to-head randomization in BE RADIANT versus secukinumab (10.46% vs 1.08% at week 16, 9.7-fold crude ratio, MH OR 10.68, Peto OR 5.57, *p* = 4.55 × 10⁻⁸; 13.40% vs 2.97% at week 48, 4.5-fold, MH OR 5.05, Peto OR 3.98, *p* = 2.27 × 10⁻⁷). Selective IL-17A blockade showed 0.41% under 2%–5% cutoffs, whereas IL-23 p19 blockade showed 0.10% in non-IBD trials and zero events exceeding 3%–5% reporting cutoffs in IBD trials (0/6,303 vs 0/2,577).
   - **Class-by-Indication IBD Divergence:** Serious IBD events diverged between rare paradoxical emergence in non-IBD IL-17 trials (0.11% vs 0.02%, Peto OR 2.95; 3 vs 0 in primary H2H IL-17 vs IL-23 RCTs) and therapeutic flare prevention in active IBD IL-23 p19 trials (1.08% vs 5.47%, ~80% pooled risk reduction, 86% lower odds, Peto OR 0.14, MH OR 0.17, *p* = 1.35 × 10⁻³⁶; class-by-indication *Q*<sub>between</sub> = 23.44, *p* = 1.29 × 10⁻⁶; pure 12-week induction sensitivity Peto OR 0.12, *Q*<sub>between</sub> = 24.82; within-non-IBD broad *Q*<sub>between</sub> = 0.83, *p* = 0.362, strict *p* = 0.064). Active-IBD serious infections also fell ~36% in pooled rate (Peto OR 0.56, *p* = 0.0079; LB sensitivity OR 0.89, *p* = 0.747).
   - **SIB Surveillance & PsA Transaminase Sensitivity:** Matched placebo-controlled trials showed low, statistically indistinguishable short-term SIB SAE rates across classes (10/21,514 active vs 0/8,876 placebo; 0.03%–0.14% across placebo-controlled and primary H2H strata, wide CIs). Guselkumab PsA trials (DISCOVER-1 LB–UB 5.5%–9.8% vs 2.4%–4.8%; DISCOVER-2 7.5%–12.6% vs 4.5%–6.9%; DISCOVER-1/2 alone UB Peto OR 1.85, *p* = 0.0039, LB OR 1.75, *p* = 0.039) drove nominal upper-bound class and all-indication signals (non-IBD IL-23 UB Peto OR 1.65, *p* = 0.0143, *q*<sub>BH</sub> = 0.186; all-indication 11-trial guselkumab UB OR 1.72, *p* = 0.0058) that attenuated under lower-bound overlap sensitivity eliminating ALT+AST double-counting (non-IBD IL-23 LB OR 1.57, *p* = 0.089, *q*<sub>BH</sub> = 0.618; 11-trial guselkumab LB OR 1.59, *p* = 0.053).
2. **Pillar 2 — Open Targets Platform v4 FAERS Disproportionality & Synonym Audit (`opentargets_il17_il23_faers_analysis.py`):**
   - Paginated all 184 significant FAERS LLR rows across 10 biologics (Open Targets HCP-only, non-fatal, primary-suspect pipeline). Under deterministic MedDRA keyword classification without independent adjudication, indication/device confounding accounted for 44.6% of rows overall (82/184), 48.2% across the four legacy high-volume biologics (secukinumab, ixekizumab, ustekinumab, adalimumab; 40/83), and exceeded 50% on secukinumab (76.5%), guselkumab (61.5%), and risankizumab (57.1%). Elevated Monte Carlo critical thresholds (6,393.15 on adalimumab; 378.30 on secukinumab vs 9.76 on bimekizumab and 6.48 on brodalumab) offer a plausible masking hypothesis for rare toxicities, while mirikizumab registered 0 significant rows. Programmatic ChEMBL auditing detected AACT cross-drug TNF-inhibitor synonyms on adalimumab and zero cross-drug collisions across the 8 primary biologics.
3. **Pillar 3 — Setting Interactions & 10-Locus Human Genetic Matrix (`il17_il23_setting_and_mechanistic_forensics.py`):**
   - Primary randomized Cochran *Q*<sub>between</sub> interactions (explicitly reporting null relative interactions alongside exploratory unadjusted cross-trial incidence contrasts) paired with live Open Targets human genetics across *IL17A*, *IL17F*, *IL17RA*, *IL17RC*, *TRAF3IP2*, *RORC*, *IL23A*, *IL12B*, *IL23R*, and *IL12RB1*. Genetic scores capture the maximum `genetic_association` score within Open Targets' top-100 `associatedDiseases` keyword union (`human_genetic_cmc_immuno_score` covers candidiasis/immunodeficiency: CMC-specific *IL17F* 0.59, *IL17RA* 0.84, *IL17RC* 0.78, *TRAF3IP2* 0.82; broader immunodeficiency *IL12B* 0.27, *IL23R* 0.41, *IL12RB1* 0.67; *RORC* 0.00 denotes Mendelian IMD42 outside top-100; IBD *IL23R* 0.95, *IL12B* 0.92), paired with gnomAD LOEUF and pLI (`gnomad_pli_score`) and ortholog-verified mouse KO counts.
4. **Pillar 4 — Verbatim 2026 NIH DailyMed HL7 SPL XML Audit (`dailymed_label_audit_il17_il23.py`):**
   - LOINC-section-scoped audit across all nine 2026 originator FDA labels (with Section 5 candidiasis scoped strictly to Infections subsections and LFT mandate regex capturing `test liver enzymes`) identifying four label-to-evidence discordances: BIMZELX omitting candidiasis and eczematous eruptions from Section 5; SILIQ retaining a SIB Boxed Warning/REMS despite low short-term randomized SAE rates; fragmented 12-, 16-, and 24-week IL-23 IBD LFT mandates (with TREMFYA permitting "if clinically indicated" testing in PsO/PsA); and SKYRIZI uniquely relaxing latent tuberculosis screening to clinical judgment while maintaining active-TB avoidance.

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `IL17_vs_IL23_Biologics_Immune_Pharmacovigilance_Preprint.pdf` | Compiled 16-page typeset academic preprint |
| `IL17_vs_IL23_Biologics_Immune_Pharmacovigilance_Preprint.md` | Full manuscript source (40 live-verified references, 39/39 PMIDs body-cited) |
| `ctgov_il17_il23_safety_analysis.py` | Pillar 1 ClinicalTrials.gov API v2 extraction & meta-analysis |
| `ctgov_il17_il23_trial_metadata.csv` | Curated metadata for 76 randomized units across 55 RCTs |
| `ctgov_il17_il23_events.csv` | Arm-level `[LB, UB]` counts across 14 baskets (1,064 rows) |
| `ctgov_il17_il23_meta_summary.csv` | Pooled Peto, MH, and DL meta-analysis summary (434 rows) |
| `opentargets_il17_il23_faers_analysis.py` | Pillar 2 Open Targets GraphQL v4 FAERS LLR & synonym audit |
| `opentargets_il17_il23_faers_llr.csv` | Full paginated FAERS LLR signals across 10 biologics (184 rows) |
| `opentargets_il17_il23_domain_summary.csv` | Per-drug confounding vs organ-toxicity domain decomposition |
| `il17_il23_setting_and_mechanistic_forensics.py` | Pillar 3 interaction tests & 10-locus Open Targets genetics |
| `il17_il23_setting_interactions.csv` | Formal *Q*<sub>between</sub>, ARD, Fisher, and trial-duration NNH matrix |
| `il17_il23_target_safety_matrix.csv` | 10-locus gnomAD LOEUF/pLI (`gnomad_pli_score`), mouse KO, and top-100 genetic scores |
| `dailymed_label_audit_il17_il23.py` | Pillar 4 NIH DailyMed HL7 SPL XML LOINC-scoped label audit |
| `dailymed_label_audit_il17_il23.csv` | Audited 2026 FDA label matrix with verbatim text snippets |
| `make_figures.py` | Strictly CSV-driven deterministic generator for all four 300-DPI PNG figures |
| `figures/fig1–fig4*.png` | Publication-grade, WCAG AA & Okabe-Ito colorblind-safe 300-DPI figures |
| `preprint_pdf_css.py`, `build_pdf.py` | Headless Chrome print stylesheet, PDF builder, and page-fill auditor |

---

## Reproducibility

Regenerate all four 300-DPI figures completely offline from the tracked CSV datasets:

```bash
uv run --with matplotlib --with pandas --with numpy python make_figures.py
```

Re-execute all four live public-API pipelines end-to-end (caches responses locally in `.cache/`):

```bash
uv run --with scipy --with pandas --with numpy python ctgov_il17_il23_safety_analysis.py
uv run --with pandas python opentargets_il17_il23_faers_analysis.py
uv run --with scipy --with pandas --with numpy python il17_il23_setting_and_mechanistic_forensics.py
uv run --with pandas python dailymed_label_audit_il17_il23.py
uv run --with matplotlib --with pandas --with numpy python make_figures.py
uv run --with markdown --with pymupdf python build_pdf.py
```
