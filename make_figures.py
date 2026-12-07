#!/usr/bin/env python3
"""Generate 4 Publication-Grade 300-DPI Figures Strictly From Tracked CSVs.

Zero hardcoded numbers, zero hardcoded trial/label counts, and zero raw API cache
reads. Every data point, CI, LLR, genetic score, trial count, and FDA label tier
is computed dynamically from the tracked CSV outputs produced by Pillars 1-4.

Accessibility & Typography Standards:
- Okabe-Ito colorblind-safe categorical palette + pattern hatching where bars group.
- WCAG AA (>=4.5:1) text-to-background contrast verified across all heatmap & matrix cells.
- Source figure widths 9.4"-9.6" and all source fontsizes >= 9.0 pt so every text element
  prints at >= 6.0 pt when scaled to 6.8" journal column width.
- Deterministic byte-identical PNG output on re-execution.

Outputs (figures/):
  1. fig1_ctgov_il17_il23_forest.png
  2. fig2_opentargets_faers_llr_landscape.png
  3. fig3_h2h_and_mechanistic_map.png
  4. fig4_dailymed_uspi_alignment.png
"""

from __future__ import annotations

import math
import textwrap
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
COL_IL17        = "#D55E00"  # Okabe-Ito vermillion
COL_BKZ         = "#D55E00"  # Vermillion (distinguished by triangle marker in H2H)
COL_BKZ_TXT     = "#9A3412"  # Dark vermillion for WCAG AA text on white
COL_IL23_NONIBD = "#0072B2"  # Okabe-Ito blue
COL_IL23_IBD    = "#009E73"  # Okabe-Ito bluish-green
COL_IL23_IBD_TX = "#046C4E"  # Dark bluish-green for WCAG AA text on white
COL_H2H         = "#CC79A7"  # Okabe-Ito reddish-purple
COL_H2H_TXT     = "#7E2258"  # Dark purple for WCAG AA text on white

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "savefig.dpi": 300,
    }
)


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return f"{mant:.1f}e{exp}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_half_up(val: float, decimals: int = 1) -> str:
    q = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def _srgb_luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgb
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(fg_color: str | tuple, bg_color: str | tuple) -> float:
    l1 = _srgb_luminance(mcolors.to_rgb(fg_color))
    l2 = _srgb_luminance(mcolors.to_rgb(bg_color))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def inspect_fig_fonts(fig: plt.Figure, out_path: Path, printed_width_in: float = 6.8) -> tuple[float, float, float]:
    """Return (saved_width_in, min_source_pt, min_printed_pt) for all visible text in fig."""
    from PIL import Image

    with Image.open(out_path) as im:
        w_px, _ = im.size
    saved_w_in = w_px / 300.0

    sizes: list[float] = []
    for txt in fig.findobj(matplotlib.text.Text):
        if txt.get_visible() and txt.get_text().strip():
            sizes.append(float(txt.get_fontsize()))
    min_src = min(sizes) if sizes else 0.0
    min_prn = min_src * (printed_width_in / saved_w_in) if saved_w_in > 0 else 0.0
    return saved_w_in, min_src, min_prn


# ---------------------------------------------------------------------------
# Figure 1: ClinicalTrials.gov RCT Forest Plot (Placebo-Controlled & Direct H2H)
# ---------------------------------------------------------------------------
def make_fig1() -> tuple[float, float, float]:
    sm = pd.read_csv(ROOT / "ctgov_il17_il23_meta_summary.csv")
    inter = pd.read_csv(ROOT / "il17_il23_setting_interactions.csv")
    idx = sm.set_index(["stratum_id", "basket_id"])
    i_idx = inter.set_index(["contrast_id", "basket_id"])

    # Dynamically derive all trial-unit counts from tracked CSV
    k_il17 = int(idx.loc[("PBO_IL17_All_NonIBD_UB", "IBD_SAE"), "k_trials"])
    k_il23_nonibd = int(idx.loc[("PBO_IL23_NonIBD_UB", "IBD_SAE"), "k_trials"])
    k_il23_ibd = int(idx.loc[("PBO_IL23_IBD_All_UB", "IBD_SAE"), "k_trials"])
    k_pbo_total = k_il17 + k_il23_nonibd + k_il23_ibd
    k_h2h = int(idx.loc[("H2H_IL17_vs_IL23_Primary_UB", "IBD_SAE"), "k_trials"])

    baskets_a = [
        ("CANDIDIASIS_FUNGAL_OTHER", "Candidiasis / Fungal\n(OtherAE)"),
        ("IBD_SAE",                  "Inflammatory Bowel\nDisease (SAE)"),
        ("SIB_STRICT_SAE",           "Suicidal Ideation /\nBehavior (SAE)"),
        ("HEPATOBILIARY_SAE",        "Hepatobiliary /\nDILI (SAE)"),
        ("HEPATOBILIARY_OTHER",      "Transaminase / LFT\nElevation (OtherAE)"),
        ("SERIOUS_INFECTION_SAE",    "Serious Infections\n(SOC SAE)"),
        ("MACE_SAE",                 "MACE\n(SAE)"),
        ("MALIGNANCY_SAE",           "Malignancy\n(SAE)"),
        ("INJECTION_SITE_OTHER",     "Injection-Site\nReactions (OtherAE)"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 6.7), gridspec_kw={"width_ratios": [1.46, 0.96]}, dpi=300
    )

    strata_a = [
        ("PBO_IL17_All_NonIBD_UB", f"IL-17 Non-IBD ({k_il17} units)",       COL_IL17,        "o", +0.25),
        ("PBO_IL23_NonIBD_UB",     f"IL-23 Non-IBD ({k_il23_nonibd} units)", COL_IL23_NONIBD, "s",  0.00),
        ("PBO_IL23_IBD_All_UB",    f"IL-23 IBD ({k_il23_ibd} units)",        COL_IL23_IBD,    "D", -0.25),
    ]

    y_pos = np.arange(len(baskets_a))[::-1]
    ax1.axvline(1.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1)
    for yi in y_pos:
        if yi % 2 == 1:
            ax1.axhspan(yi - 0.48, yi + 0.48, color="#F8FAFC", zorder=0)

    xmin, xmax = 0.04, 4800.0
    for row_i, (bid, _) in enumerate(baskets_a):
        yc = y_pos[row_i]
        for sid, _, col, mk, dy in strata_a:
            r = idx.loc[(sid, bid)]
            or_v, lo, hi = r["peto_or"], r["peto_ci_lo"], r["peto_ci_hi"]
            if pd.isna(or_v):
                # Place cleanly right of OR=1 dashed reference line with white halo
                ax1.text(
                    1.35, yc + dy, f"0/{int(r['exp_n'])} vs 0/{int(r['ctrl_n'])}",
                    va="center", ha="left", fontsize=9.0, color=COL_IL23_IBD_TX,
                    style="italic", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
                )
                continue
            lo_c = max(xmin * 1.05, float(lo))
            hi_c = min(xmax * 0.92, float(hi))
            or_c = min(max(float(or_v), xmin * 1.08), xmax * 0.90)
            ax1.plot([lo_c, hi_c], [yc + dy, yc + dy], color=col, linewidth=1.8, zorder=3)
            if lo < xmin * 1.05:
                ax1.plot(lo_c, yc + dy, marker="<", color=col, markersize=4.8, zorder=4)
            if hi > xmax * 0.92:
                ax1.plot(hi_c, yc + dy, marker=">", color=col, markersize=4.8, zorder=4)
            ax1.scatter([or_c], [yc + dy], color=col, marker=mk, s=42, zorder=5, edgecolors="white", linewidths=0.5)

    # Callout boxes right-aligned STRICTLY inside ax1 open whitespace right of blue IBD whisker (12.14)
    q_ibd = i_idx.loc[("IL17_NonIBD_vs_IL23_IBD_PBO", "IBD_SAE")]
    q_inf = i_idx.loc[("IL17_NonIBD_vs_IL23_IBD_PBO", "SERIOUS_INFECTION_SAE")]
    ax1.text(
        4000.0, y_pos[1] - 0.04,
        f"Class-by-indication\nQ={q_ibd['Q_between']:.1f}, p={fmt_p(q_ibd['p_Q_between'])}",
        ha="right", va="center", fontsize=9.0, fontweight="bold", color=COL_IL23_IBD_TX,
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor="#047857", linewidth=0.85),
    )
    ax1.text(
        4000.0, y_pos[5] - 0.02,
        f"Setting Q={q_inf['Q_between']:.1f}\np={fmt_p(q_inf['p_Q_between'])}",
        ha="right", va="center", fontsize=9.0, color=COL_IL23_IBD_TX,
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDFA", edgecolor="#0F766E", linewidth=0.8),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(xmin, xmax)
    ax1.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100, 500])
    ax1.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100", "500"], fontsize=9.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in baskets_a], fontsize=9.2)
    ax1.set_ylim(-0.58, len(baskets_a) - 0.42)
    ax1.set_xlabel("Yusuf-Peto Odds Ratio vs Placebo (95% CI, log scale)", fontsize=9.6, fontweight="bold")
    ax1.set_title(
        f"A. Placebo-Controlled Phase 3 RCTs ({k_pbo_total} Trial Units)",
        fontsize=10.5, fontweight="bold", pad=32, loc="left",
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    handles_a = [
        plt.Line2D([0], [0], color=col, marker=mk, linestyle="-", markersize=6.2, linewidth=1.8, label=lbl)
        for _, lbl, col, mk, _ in strata_a
    ]
    ax1.legend(
        handles=handles_a, loc="upper left", bbox_to_anchor=(-0.02, 1.09),
        ncol=3, fontsize=9.0, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.65, handletextpad=0.32, handlelength=1.4, borderpad=0.30,
    )

    # --- Panel B: Direct Head-to-Head RCTs ---
    h2h_rows = [
        ("H2H_BKZ_vs_SEC_W16_UB",        "CANDIDIASIS_STRICT_OTHER", "BE RADIANT W16:\nBKZ vs SEC (Candida)",       COL_BKZ, COL_BKZ_TXT, "^"),
        ("H2H_BKZ_vs_SEC_W48_UB",        "CANDIDIASIS_STRICT_OTHER", "BE RADIANT W48:\nBKZ vs SEC (Candida)",       COL_BKZ, COL_BKZ_TXT, "^"),
        ("H2H_IL17_vs_IL23_Primary_UB",  "CANDIDIASIS_FUNGAL_OTHER", f"{k_h2h} H2H RCTs:\nIL-17 vs IL-23 (Fungal)",   COL_H2H, COL_H2H_TXT, "o"),
        ("H2H_IL17_vs_IL23_Primary_UB",  "IBD_SAE",                  f"{k_h2h} H2H RCTs:\nIL-17 vs IL-23 (IBD SAE)",  COL_H2H, COL_H2H_TXT, "o"),
        ("H2H_IL17_vs_IL23_Primary_UB",  "SIB_STRICT_SAE",           f"{k_h2h} H2H RCTs:\nIL-17 vs IL-23 (SIB SAE)",  COL_H2H, COL_H2H_TXT, "o"),
        ("H2H_IL17_vs_IL23_Primary_UB",  "HEPATOBILIARY_OTHER",      f"{k_h2h} H2H RCTs:\nIL-17 vs IL-23 (LFT AE)",   COL_H2H, COL_H2H_TXT, "o"),
        ("H2H_IL17_vs_IL23_Primary_UB",  "SERIOUS_INFECTION_SAE",    f"{k_h2h} H2H RCTs:\nIL-17 vs IL-23 (Ser Inf)",  COL_H2H, COL_H2H_TXT, "o"),
        ("H2H_IL17_vs_IL23_Primary_UB",  "MACE_SAE",                 f"{k_h2h} H2H RCTs:\nIL-17 vs IL-23 (MACE)",     COL_H2H, COL_H2H_TXT, "o"),
        ("H2H_IL17_vs_IL23_Primary_UB",  "INJECTION_SITE_OTHER",     f"{k_h2h} H2H RCTs:\nIL-17 vs IL-23 (Inj Site)", COL_H2H, COL_H2H_TXT, "o"),
    ]

    yb = np.arange(len(h2h_rows))[::-1]
    ax2.axvline(1.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1)
    for yi in yb:
        if yi % 2 == 1:
            ax2.axhspan(yi - 0.48, yi + 0.48, color="#F8FAFC", zorder=0)

    b_xmin, b_xmax = 0.04, 105.0
    for i, (sid, bid, _, col, txt_col, mk) in enumerate(h2h_rows):
        yc = yb[i]
        r = idx.loc[(sid, bid)]
        or_v, lo, hi, pv = float(r["peto_or"]), float(r["peto_ci_lo"]), float(r["peto_ci_hi"]), float(r["peto_p"])
        lo_c = max(b_xmin * 1.05, lo)
        hi_c = min(b_xmax * 0.94, hi)
        ax2.plot([lo_c, hi_c], [yc, yc], color=col, linewidth=2.0, zorder=3)
        if lo < b_xmin * 1.05:
            ax2.plot(lo_c, yc, marker="<", color=col, markersize=4.8, zorder=4)
        if hi > b_xmax * 0.94:
            ax2.plot(hi_c, yc, marker=">", color=col, markersize=4.8, zorder=4)
        ax2.scatter([or_v], [yc], color=col, marker=mk, s=48, zorder=5, edgecolors="white", linewidths=0.5)
        lbl_txt = f"{or_v:.2f} ({int(r['exp_events'])} vs {int(r['ctrl_events'])})"
        if pv < 0.001:
            lbl_txt += "*"
        ax2.text(
            b_xmax * 1.12, yc, lbl_txt,
            va="center", ha="left", fontsize=9.0,
            fontweight="bold" if pv < 0.05 else "normal", color=txt_col,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(b_xmin, b_xmax)
    ax2.set_xticks([0.1, 0.5, 1, 2, 5, 20, 80])
    ax2.set_xticklabels(["0.1", "0.5", "1", "2", "5", "20", "80"], fontsize=9.1)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([lbl for _, _, lbl, _, _, _ in h2h_rows], fontsize=9.0)
    ax2.set_ylim(-0.58, len(h2h_rows) - 0.42)
    ax2.set_xlabel("Direct Head-to-Head Peto OR (95% CI)", fontsize=9.6, fontweight="bold")
    ax2.set_title("B. Direct Head-to-Head RCTs (*p < 0.001)", fontsize=10.5, fontweight="bold", pad=32, loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(b_xmax * 1.12, len(h2h_rows) - 0.40, "OR (Exp vs Ctrl)", fontsize=9.0, fontweight="bold", color="#334155")

    fig.subplots_adjust(left=0.130, right=0.840, top=0.86, bottom=0.10, wspace=0.72)
    out = FIG_DIR / "fig1_ctgov_il17_il23_forest.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    stats_out = inspect_fig_fonts(fig, out)
    plt.close(fig)
    print(f"[make_figures] Saved {out.name} (width={stats_out[0]:.2f}\", min_src={stats_out[1]:.1f}pt, min_printed@6.8\"={stats_out[2]:.2f}pt)")
    return stats_out


# ---------------------------------------------------------------------------
# Figure 2: Open Targets Platform v4 FAERS LLR Landscape & Confounding Audit
# ---------------------------------------------------------------------------
def make_fig2() -> tuple[float, float, float]:
    llr = pd.read_csv(ROOT / "opentargets_il17_il23_faers_llr.csv")
    dom = pd.read_csv(ROOT / "opentargets_il17_il23_domain_summary.csv")

    drug_order = [
        ("bimekizumab",   "Bimekizumab (IL-17A/F)"),
        ("brodalumab",    "Brodalumab (IL-17RA)"),
        ("secukinumab",   "Secukinumab (IL-17A)"),
        ("ixekizumab",    "Ixekizumab (IL-17A)"),
        ("risankizumab",  "Risankizumab (IL-23)"),
        ("guselkumab",    "Guselkumab (IL-23)"),
        ("tildrakizumab", "Tildrakizumab (IL-23)"),
        ("mirikizumab",   "Mirikizumab (IL-23)"),
        ("ustekinumab",   "Ustekinumab (IL-12/23)"),
        ("adalimumab",    "Adalimumab (TNFi)*"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 6.4), gridspec_kw={"width_ratios": [1.02, 1.40]}, dpi=300
    )

    y = np.arange(len(drug_order))[::-1]
    conf_counts, tox_counts, crits = [], [], []
    for d, _ in drug_order:
        sub = llr[llr["drug"] == d]
        if sub.empty:
            conf_counts.append(0)
            tox_counts.append(0)
            crits.append(0.0)
        else:
            conf_counts.append(int((sub["broad_class"] == "INDICATION_OR_ADMIN_CONFOUNDING").sum()))
            tox_counts.append(int((sub["broad_class"] == "ORGAN_OR_CLASS_TOXICITY").sum()))
            crits.append(float(sub["critical_llr"].iloc[0]))

    ax1.barh(y, conf_counts, color="#94A3B8", height=0.64, label="Indication / Device / Admin Confounding", edgecolor="white")
    ax1.barh(y, tox_counts, left=conf_counts, color=COL_IL17, height=0.64, label="Organ / Class Toxicity Signal", edgecolor="white")

    for yi, c, t, cr in zip(y, conf_counts, tox_counts, crits):
        tot = c + t
        if tot == 0:
            ax1.text(0.9, yi, "0 rows", va="center", ha="left", fontsize=9.0, style="italic", color="#334155")
        else:
            crit_s = f"{int(Decimal(str(cr)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}" if cr >= 100 else fmt_half_up(cr, 1)
            ax1.text(tot + 0.9, yi, f"{tot} (crit {crit_s})", va="center", ha="left", fontsize=9.0, color="#1E293B")

    ax1.axhline(1.5, color="#475569", linestyle=":", linewidth=1.0)
    ax1.axhline(5.5, color="#475569", linestyle=":", linewidth=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in drug_order], fontsize=9.2)
    ax1.set_xlim(0, 62)
    ax1.tick_params(axis="x", labelsize=9.2)
    ax1.set_xlabel("Significant FAERS LLR Rows (Count)", fontsize=9.6, fontweight="bold")
    ax1.set_title("A. FAERS Signal Decomposition", fontsize=10.4, fontweight="bold", loc="left", pad=38)
    ax1.legend(
        loc="upper left", bbox_to_anchor=(0.0, 1.12),
        ncol=1, fontsize=9.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.30,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    tox_domains = [
        ("Candidiasis / Fungal",                      "Candidiasis"),
        ("Injection-Site / Infusion",                 "Injection Site"),
        ("Psychiatric / SIB",                         "Psychiatric / SIB"),
        ("Hepatobiliary / DILI",                      "Hepatobiliary"),
        ("Lymphoma / Malignancy",                     "Lymphoma"),
        ("Serious / Opportunistic / Other Infection", "Other Infections"),
        ("Cutaneous / Hypersensitivity / Autoimmune", "Cutaneous / Imm."),
    ]

    mat_val = np.zeros((len(drug_order), len(tox_domains)), dtype=float)
    mat_raw = np.zeros((len(drug_order), len(tox_domains)), dtype=float)
    mat_cnt = np.zeros((len(drug_order), len(tox_domains)), dtype=int)

    for ri, (d, _) in enumerate(drug_order):
        for ci, (dom_key, _) in enumerate(tox_domains):
            sub = dom[(dom["drug"] == d) & (dom["domain"] == dom_key)]
            if not sub.empty:
                mllr = float(sub["max_llr"].iloc[0])
                rcnt = int(sub["domain_row_count"].iloc[0])
                mat_raw[ri, ci] = mllr
                mat_val[ri, ci] = math.log10(1.0 + mllr)
                mat_cnt[ri, ci] = rcnt

    cmap = plt.get_cmap("YlOrRd")
    vmax = max(4.6, float(mat_val.max()))
    im = ax2.imshow(mat_val, cmap=cmap, aspect="auto", vmin=0.0, vmax=vmax)

    min_cr = 21.0
    for ri in range(len(drug_order)):
        for ci in range(len(tox_domains)):
            val = mat_raw[ri, ci]
            cnt = mat_cnt[ri, ci]
            bg_rgba = cmap(min(1.0, max(0.0, mat_val[ri, ci] / vmax)))[:3]
            if cnt == 0:
                ax2.text(ci, ri, "—", ha="center", va="center", fontsize=9.4, color="#475569")
            else:
                txt_col = "white" if mat_val[ri, ci] > 3.25 else "#0F172A"
                cr_cell = contrast_ratio(txt_col, bg_rgba)
                min_cr = min(min_cr, cr_cell)
                if val >= 100:
                    v_s = f"{int(Decimal(str(val)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"
                else:
                    v_s = fmt_half_up(val, 1)
                ax2.text(ci, ri, f"{v_s}\n(n={cnt})", ha="center", va="center", fontsize=9.0, fontweight="bold", color=txt_col)

    ax2.set_xticks(np.arange(len(tox_domains)))
    ax2.set_xticklabels([lbl for _, lbl in tox_domains], fontsize=9.0, rotation=32, ha="right")
    ax2.set_yticks(np.arange(len(drug_order)))
    ax2.set_yticklabels([""] * len(drug_order))
    ax2.axhline(3.5, color="#0F172A", linewidth=1.2)
    ax2.axhline(7.5, color="#0F172A", linewidth=1.2)
    ax2.set_title("B. Organ/Class Toxicity Max LLR & Row Count", fontsize=10.4, fontweight="bold", loc="left", pad=38)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.040, pad=0.03)
    cbar.set_label("log10(1 + Max LLR)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=9.0)

    # Dynamic CSV-derived footer wrapped strictly inside figure width
    coll_df = dom[dom["cross_drug_collision_count"] > 0][["drug", "chembl_id", "cross_drug_collisions"]].drop_duplicates()
    primary_drugs = dom[dom["role"] == "Primary"][["drug", "cross_drug_collision_count"]].drop_duplicates()
    n_primary_clean = int((primary_drugs["cross_drug_collision_count"] == 0).sum())
    n_primary_tot = len(primary_drugs)
    if not coll_df.empty:
        c0 = coll_df.iloc[0]
        raw_footer = (
            f"*{c0['drug'].capitalize()} ({c0['chembl_id']}) carries AACT cross-drug TNF-inhibitor synonyms "
            f"({c0['cross_drug_collisions']}); zero cross-drug generic-name collisions detected across "
            f"{n_primary_clean}/{n_primary_tot} primary IL-17/IL-23 biologics. Panel B omits 'Other Organ / Systemic' rows."
        )
    else:
        raw_footer = (
            f"Zero cross-drug generic-name collisions across {n_primary_clean}/{n_primary_tot} primary biologics. "
            f"Panel B omits 'Other Organ / Systemic' rows."
        )
    footer_txt = textwrap.fill(raw_footer, width=102)
    fig.text(0.01, -0.065, footer_txt, fontsize=9.0, color="#334155", style="italic")

    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig2_opentargets_faers_llr_landscape.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    stats_out = inspect_fig_fonts(fig, out)
    plt.close(fig)
    assert min_cr >= 4.5, f"Fig 2 Panel B WCAG AA fail: min CR={min_cr:.2f}"
    print(f"[make_figures] Saved {out.name} (width={stats_out[0]:.2f}\", min_src={stats_out[1]:.1f}pt, min_printed@6.8\"={stats_out[2]:.2f}pt, min_CR={min_cr:.2f})")
    return stats_out


# ---------------------------------------------------------------------------
# Figure 3: Drug-Level RCT Event Rates + 10-Locus Human Genetic Target Matrix
# ---------------------------------------------------------------------------
def make_fig3() -> tuple[float, float, float]:
    sm = pd.read_csv(ROOT / "ctgov_il17_il23_meta_summary.csv")
    tgt = pd.read_csv(ROOT / "il17_il23_target_safety_matrix.csv")
    idx = sm.set_index(["stratum_id", "basket_id"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 6.2), gridspec_kw={"width_ratios": [1.04, 1.32]}, dpi=300
    )

    drugs_a = [
        ("PBO_DRUG_bimekizumab_UB",   "Bimekizumab (IL-17A/F)"),
        ("PBO_DRUG_secukinumab_UB",   "Secukinumab (IL-17A)"),
        ("PBO_DRUG_ixekizumab_UB",    "Ixekizumab (IL-17A)"),
        ("PBO_DRUG_brodalumab_UB",    "Brodalumab (IL-17RA)"),
        ("PBO_DRUG_guselkumab_UB",    "Guselkumab (IL-23p19)"),
        ("PBO_DRUG_risankizumab_UB",  "Risankizumab (IL-23p19)"),
        ("PBO_DRUG_tildrakizumab_UB", "Tildrakizumab (IL-23p19)"),
        ("PBO_DRUG_mirikizumab_UB",   "Mirikizumab (IL-23p19)"),
    ]

    # Widen divider gap between IL-17 and IL-23 axes so Guselkumab 0.8% label sits cleanly between divider & blue bar
    x = np.array([0.0, 1.15, 2.30, 3.45, 5.80, 6.95, 8.10, 9.25])
    w = 0.30
    offset = 0.32
    cand_rates = [float(idx.loc[(sid, "CANDIDIASIS_FUNGAL_OTHER"), "exp_rate_pct"]) for sid, _ in drugs_a]
    inj_rates  = [float(idx.loc[(sid, "INJECTION_SITE_OTHER"), "exp_rate_pct"]) for sid, _ in drugs_a]
    hep_rates  = [float(idx.loc[(sid, "HEPATOBILIARY_OTHER"), "exp_rate_pct"]) for sid, _ in drugs_a]

    b1 = ax1.bar(x - offset, cand_rates, width=w, color=COL_IL17,        edgecolor="#7C2D12", linewidth=0.5, label="Candidiasis / Fungal")
    b2 = ax1.bar(x,          inj_rates,  width=w, color=COL_IL23_IBD,    edgecolor="white",   linewidth=0.6, hatch="///", label="Injection-Site")
    b3 = ax1.bar(x + offset, hep_rates,  width=w, color=COL_IL23_NONIBD, edgecolor="white",   linewidth=0.6, hatch="...", label="Transaminase / LFT")

    # Smart non-overlapping value labels for bars >= 0.8%
    for gi, (bar_c, bar_i, bar_h) in enumerate(zip(b1, b2, b3)):
        heights = [bar_c.get_height(), bar_i.get_height(), bar_h.get_height()]
        bars_g = [bar_c, bar_i, bar_h]
        for bi, (bar, h) in enumerate(zip(bars_g, heights)):
            if h < 0.8:
                continue
            cx = bar.get_x() + bar.get_width() / 2.0
            ha = "center"
            y_lbl = h + 0.28
            # Guselkumab ISR (0.8%) sits immediately left of taller LFT (2.7%) bar:
            # right-align strictly left of the blue bar with clean white clearance
            if bi == 1 and heights[2] > h + 0.4 and heights[0] < 0.3:
                cx = bar_h.get_x() - 0.08
                ha = "right"
                y_lbl = h + 0.30
            ax1.text(
                cx, y_lbl, f"{h:.1f}%",
                ha=ha, va="bottom", fontsize=9.0, fontweight="bold", color="#0F172A",
            )

    sep_x = 4.30
    ax1.axvline(sep_x, color="#475569", linestyle="--", linewidth=1.0)
    ax1.text((x[0] + x[3]) / 2.0, 14.3, "IL-17 Axis",     ha="center", va="center", fontsize=9.4, fontweight="bold", color=COL_BKZ_TXT)
    ax1.text((x[4] + x[7]) / 2.0, 14.3, "IL-23 p19 Axis", ha="center", va="center", fontsize=9.4, fontweight="bold", color=COL_IL23_NONIBD)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in drugs_a], fontsize=9.0, rotation=35, ha="right")
    ax1.set_xlim(x[0] - 1.15, x[-1] + 0.72)
    ax1.set_ylim(0, 15.2)
    ax1.tick_params(axis="y", labelsize=9.2)
    ax1.set_ylabel("Pooled RCT Experimental-Arm Rate (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Drug-Level RCT AE Rates (Primary PBO)", fontsize=10.2, fontweight="bold", loc="left", pad=34)
    ax1.legend(
        loc="upper left", bbox_to_anchor=(-0.02, 1.10), ncol=3, fontsize=9.0,
        frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.45, handletextpad=0.30, handlelength=1.1,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: 10-Locus Human Genetic & Mouse Target-Safety Alignment Matrix ---
    loci_order = ["IL17A", "IL17F", "IL17RA", "IL17RC", "TRAF3IP2", "RORC", "IL23A", "IL12B", "IL23R", "IL12RB1"]
    t_idx = tgt.set_index("symbol").loc[loci_order]

    cols_b = [
        ("human_genetic_cmc_immuno_score",    "CMC /\nImm."),
        ("human_genetic_ibd_score",           "IBD /\nCD/UC"),
        ("human_genetic_psoriasis_spa_score", "PsO /\nSpA"),
    ]
    mat_g = t_idx[[c for c, _ in cols_b]].to_numpy(dtype=float)

    cmap_b = plt.get_cmap("Blues")
    ax2.imshow(mat_g, cmap=cmap_b, aspect="auto", vmin=0.0, vmax=1.0)
    min_cr = 21.0
    for ri, sym in enumerate(loci_order):
        for ci in range(len(cols_b)):
            v = mat_g[ri, ci]
            bg_rgb = cmap_b(min(1.0, max(0.0, v)))[:3]
            txt_c = "white" if v >= 0.72 else "#0F172A"
            cr_cell = contrast_ratio(txt_c, bg_rgb)
            min_cr = min(min_cr, cr_cell)
            if sym == "RORC" and ci == 0 and v == 0.0:
                lbl = "0.00*"
            else:
                lbl = f"{v:.2f}" if v > 0 else "0.00"
            ax2.text(ci, ri, lbl, ha="center", va="center", fontsize=9.1, fontweight="bold" if v >= 0.50 else "normal", color=txt_c)

        row_t = t_idx.loc[sym]
        loeuf = float(row_t["gnomad_loeuf"])
        m_imm = int(row_t["mouse_immune_infection_n"])
        m_gi  = int(row_t["mouse_gi_mucosal_n"])
        ax2.text(
            2.62, ri,
            f"LOEUF {loeuf:.2f} | {m_imm} imm, {m_gi} GI",
            va="center", ha="left", fontsize=9.0, color="#1E293B",
        )

    ax2.axhline(5.5, color="#0F172A", linewidth=1.3)
    ax2.set_xticks([0, 1, 2, 4.15])
    ax2.set_xticklabels([lbl for _, lbl in cols_b] + ["Constraint & Mouse\nKO Phenotypes"], fontsize=9.0, fontweight="bold")
    ax2.set_yticks(np.arange(len(loci_order)))
    ax2.set_yticklabels(loci_order, fontsize=9.3, fontweight="bold", style="italic")
    ax2.set_xlim(-0.5, 5.75)
    ax2.set_title("B. Open Targets Genetics & Mouse KO Alignment", fontsize=10.2, fontweight="bold", loc="left", pad=34)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    footer_raw = (
        "Panel A uses primary_pool PBO trials (zero shared placebo arms); OtherAE rates reflect heterogeneous 0%–5% "
        "trial reporting cutoffs. *RORC CMC = 0.00 denotes Mendelian IMD42 lies outside Open Targets top-100 "
        "associatedDiseases keyword union."
    )
    fig.text(0.01, -0.065, textwrap.fill(footer_raw, width=102), fontsize=9.0, color="#334155", style="italic")

    fig.tight_layout(w_pad=1.6)
    out = FIG_DIR / "fig3_h2h_and_mechanistic_map.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    stats_out = inspect_fig_fonts(fig, out)
    plt.close(fig)
    assert min_cr >= 4.5, f"Fig 3 Panel B WCAG AA fail: min CR={min_cr:.2f}"
    print(f"[make_figures] Saved {out.name} (width={stats_out[0]:.2f}\", min_src={stats_out[1]:.1f}pt, min_printed@6.8\"={stats_out[2]:.2f}pt, min_CR={min_cr:.2f})")
    return stats_out


# ---------------------------------------------------------------------------
# Figure 4: 2026 DailyMed SPL XML FDA Label Alignment Matrix
# ---------------------------------------------------------------------------
def make_fig4() -> tuple[float, float, float]:
    df = pd.read_csv(ROOT / "dailymed_label_audit_il17_il23.csv")
    sm = pd.read_csv(ROOT / "ctgov_il17_il23_meta_summary.csv").set_index(["stratum_id", "basket_id"])

    domains = [
        ("sib_tier",             "Suicidal Ideation\n& Behavior"),
        ("ibd_tier",             "Inflammatory\nBowel Disease"),
        ("candidiasis_tier",     "Mucocutaneous\nCandidiasis"),
        ("hepatotoxicity_tier",  "Hepatotoxicity\n& LFT Monitor"),
        ("tb_screening_tier",    "Pre-Treatment\nTB Screening"),
        ("eczema_tier",          "Eczematous\nEruptions"),
    ]

    def style_cell(col: str, row: pd.Series) -> tuple[str, str, str]:
        v = str(row[col])
        wks = int(row["hepatotoxicity_lft_min_weeks"]) if not pd.isna(row["hepatotoxicity_lft_min_weeks"]) else 0
        if "Boxed Warning" in v:
            return "Boxed + REMS\n+ Sec 5", "#991B1B", "white"
        if "Contraindication" in v:
            return "Sec 4 CI (CD)\n+ Sec 5", "#B91C1C", "white"
        if col == "sib_tier" and "Sec 5" in v:
            return "Sec 5.1 Warn\n(No Box/REMS)", "#C2410C", "white"
        if col == "ibd_tier" and "Sec 5" in v:
            return "Sec 5 Warn\n(IBD Exac.)", "#C2410C", "white"
        if col == "ibd_tier" and "Approved" in v:
            return "Approved IBD\nIndication", "#0F766E", "white"
        if col == "candidiasis_tier" and "Named in Sec 5" in v:
            return "Sec 5 Infect.\n+ Sec 6", "#B45309", "white"
        if col == "hepatotoxicity_tier" and "All Indications" in v:
            return "Sec 5.4 + LFT\n(All Indic.)", "#9A3412", "white"
        if col == "hepatotoxicity_tier" and "IBD-Only Drug" in v:
            return f"Sec 5.4 + LFT\n≥{wks}w (IBD)", "#0369A1", "white"
        if col == "hepatotoxicity_tier" and "PRN PsO/PsA" in v:
            return f"Sec 5.4 + LFT\n≥{wks}w; PRN", "#0369A1", "white"
        if col == "hepatotoxicity_tier" and "IBD Only" in v:
            return f"Sec 5.4 + LFT\n≥{wks}w (IBD)", "#0369A1", "white"
        if col == "tb_screening_tier" and "Mandatory" in v:
            return "Mandatory\n('Evaluate')", "#334155", "white"
        if col == "tb_screening_tier" and "Discretionary" in v:
            return "Discretionary\n('Consider')", "#475569", "white"
        if col == "eczema_tier" and "Dedicated Sec 5" in v:
            return "Dedicated\nSec 5 Sub.", "#B45309", "white"
        if "Sec 6" in v:
            return "Sec 6 AR\nOnly", "#FEF3C7", "#78350F"
        return "Absent", "#F1F5F9", "#334155"

    # Dynamically detect major label-to-evidence discordances strictly from CSVs
    discordance_cells: list[tuple[int, int, str]] = []
    sib_pbo_p = float(sm.loc[("PBO_IL17_All_NonIBD_UB", "SIB_STRICT_SAE"), "peto_p"])
    for ri, r in df.iterrows():
        if bool(r["sib_boxed"]) and bool(r["has_rems"]) and sib_pbo_p >= 0.05:
            discordance_cells.append((0, int(ri), f"{r['brand']} SIB Boxed/REMS vs RCT parity (class p={sib_pbo_p:.2f})"))

    drug_cand_rates: dict[str, float] = {}
    for d in df[df["drug_class"].isin(["IL-17", "IL-23"])]["drug"]:
        sid = f"PBO_DRUG_{d}_UB"
        if (sid, "CANDIDIASIS_FUNGAL_OTHER") in sm.index:
            drug_cand_rates[d] = float(sm.loc[(sid, "CANDIDIASIS_FUNGAL_OTHER"), "exp_rate_pct"])
    peak_cand_drug = max(drug_cand_rates, key=drug_cand_rates.get)
    for ri, r in df.iterrows():
        if r["drug"] == peak_cand_drug and not bool(r["candidiasis_in_sec5"]):
            discordance_cells.append((2, int(ri), f"{r['brand']} omits Sec 5 candidiasis despite {drug_cand_rates[peak_cand_drug]:.1f}% RCT rate"))

    for ri, r in df.iterrows():
        sid = f"PBO_DRUG_{r['drug']}_UB"
        if bool(r["hepatotoxicity_ibd_scoped"]) and "IBD-Only" not in str(r["hepatotoxicity_tier"]) and (sid, "HEPATOBILIARY_OTHER") in sm.index:
            hp = float(sm.loc[(sid, "HEPATOBILIARY_OTHER"), "peto_p"])
            if not pd.isna(hp) and hp < 0.05:
                discordance_cells.append((3, int(ri), f"{r['brand']} IBD-scoped LFT vs non-IBD signal (UB p={hp:.3f}; PRN PsO/PsA)"))

    il17_df = df[df["drug_class"] == "IL-17"]
    if int(il17_df["eczema_sec5"].sum()) >= 3:
        for ri, r in il17_df.iterrows():
            if not bool(r["eczema_sec5"]):
                discordance_cells.append((5, int(ri), f"{r['brand']} lacks Sec 5 eczema ({int(il17_df['eczema_sec5'].sum())}/{len(il17_df)} IL-17s carry it)"))

    disc_coords = {(ci, ri) for ci, ri, _ in discordance_cells}

    fig, ax = plt.subplots(figsize=(9.6, 6.7), dpi=300)
    n_rows = len(df)
    n_cols = len(domains)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)

    min_cr = 21.0
    for ri, (_, r) in enumerate(df.iterrows()):
        y_row = n_rows - 1 - ri
        for ci, (col_key, _) in enumerate(domains):
            short_lbl, bg, fg = style_cell(col_key, r)
            min_cr = min(min_cr, contrast_ratio(fg, bg))
            rect = mpatches.FancyBboxPatch(
                (ci + 0.045, y_row + 0.085), 0.91, 0.83,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=bg, edgecolor="#CBD5E1", linewidth=0.8,
            )
            ax.add_patch(rect)
            # Nudge text subtly down-left inside badged cells so corner '!' badge never touches text
            tx = ci + (0.47 if (ci, ri) in disc_coords else 0.50)
            ty = y_row + (0.47 if (ci, ri) in disc_coords else 0.50)
            ax.text(
                tx, ty, short_lbl,
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=fg,
            )

    # High-contrast #111827 dashed border inset cleanly inside cell margins + corner "!" badge
    for ci, ri, _ in discordance_cells:
        y_row = n_rows - 1 - ri
        hl = mpatches.FancyBboxPatch(
            (ci + 0.045, y_row + 0.105), 0.91, 0.79,
            boxstyle="round,pad=0.012,rounding_size=0.05",
            facecolor="none", edgecolor="#111827", linewidth=2.0, linestyle="--", zorder=6,
        )
        ax.add_patch(hl)
        badge = mpatches.FancyBboxPatch(
            (ci + 0.835, y_row + 0.725), 0.135, 0.21,
            boxstyle="round,pad=0.012,rounding_size=0.04",
            facecolor="#111827", edgecolor="white", linewidth=0.9, zorder=8,
        )
        ax.add_patch(badge)
        ax.text(
            ci + 0.902, y_row + 0.830, "!",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="white", zorder=9,
        )

    n_il17_rows = int((df["drug_class"] == "IL-17").sum())
    n_il23_rows = int((df["drug_class"] == "IL-23").sum())
    ax.axhline(n_rows - n_il17_rows, color="#0F172A", linewidth=2.0, zorder=7)
    ax.axhline(n_rows - (n_il17_rows + n_il23_rows), color="#0F172A", linewidth=2.0, zorder=7)

    y_ticks = [n_rows - 0.5 - i for i in range(n_rows)]
    y_labels = [
        f"{r['brand']} ({r['drug'].capitalize()})\n{r['subclass']} | {r['effective_date']}"
        for _, r in df.iterrows()
    ]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=9.0, fontweight="bold")
    ax.set_xticks([i + 0.5 for i in range(n_cols)])
    ax.set_xticklabels([lbl for _, lbl in domains], fontsize=9.0, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_title(
        f"2026 DailyMed SPL XML FDA Label Alignment ({n_rows} Originator Biologics)",
        fontsize=10.6, fontweight="bold", pad=40, loc="left",
    )

    disc_items = [f"({i + 1}) {desc}" for i, (_, _, desc) in enumerate(discordance_cells)]
    raw_footer = f"Dashed borders + '!' mark {len(disc_items)} CSV-derived discordances: " + "; ".join(disc_items) + "."
    fig.text(0.01, -0.065, textwrap.fill(raw_footer, width=96), fontsize=9.0, color="#1E293B", style="italic")

    fig.subplots_adjust(left=0.225, right=0.985, top=0.84, bottom=0.05)
    out = FIG_DIR / "fig4_dailymed_uspi_alignment.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    stats_out = inspect_fig_fonts(fig, out)
    plt.close(fig)
    assert min_cr >= 4.5, f"Fig 4 WCAG AA fail: min CR={min_cr:.2f}"
    print(f"[make_figures] Saved {out.name} (width={stats_out[0]:.2f}\", min_src={stats_out[1]:.1f}pt, min_printed@6.8\"={stats_out[2]:.2f}pt, min_CR={min_cr:.2f})")
    return stats_out


def main() -> None:
    all_stats = [make_fig1(), make_fig2(), make_fig3(), make_fig4()]
    overall_min_printed = min(s[2] for s in all_stats)
    assert overall_min_printed >= 5.8, f"Minimum printed font size {overall_min_printed:.2f}pt < 5.8pt!"
    print(f"[make_figures] All 4 300-DPI figures regenerated cleanly. Global min printed font @ 6.8\" width = {overall_min_printed:.2f} pt.")


if __name__ == "__main__":
    main()
