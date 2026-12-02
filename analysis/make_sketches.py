#!/usr/bin/env python3
"""
Generate high-contrast structural wireframe sketches for:
  1. Figure 1 (Introduction Teaser): Diagonal Confounding vs Off-Diagonal Second-Order Swap + Multi-Domain Suite
  2. Figure 2 (Method Overview): RecurSwap-Bench Protocol, 5-Tier Causal Ladder, Anti-Collapse DiagReg & 6 Feedback Regimes

These crisp structural sketches serve as exact layout blueprints for image_gen so the final
ACL 2027 publication figures have zero layout errors, zero visual clutter, and restrained flat academic styling.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = "paper/figures/sketches"
os.makedirs(OUT_DIR, exist_ok=True)


def box(ax, x, y, w, h, title="", body="", fc="#FFFFFF", ec="#1E293B", lw=1.6,
        title_size=10.5, body_size=8.6, title_color="#0F172A", body_color="#334155",
        rad=0.015, ls="-", align="center", header_band=None):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2
    )
    ax.add_patch(p)
    if header_band:
        hb = FancyBboxPatch(
            (x, y + h - header_band[0]), w, header_band[0],
            boxstyle=f"round,pad=0.002,rounding_size={rad*0.7}",
            facecolor=header_band[1], edgecolor="none", zorder=2.5
        )
        ax.add_patch(hb)
        ax.text(x + w / 2, y + h - header_band[0] / 2, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=header_band[2], zorder=4)
        if body:
            tx = x + 0.014 if align == "left" else x + w / 2
            ax.text(tx, y + (h - header_band[0]) / 2, body,
                    ha=align, va="center", fontsize=body_size, color=body_color,
                    linespacing=1.32, zorder=4)
    else:
        if title and body:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
            tx = x + 0.012 if align == "left" else x + w / 2
            ax.text(tx, y + h * 0.34, body, ha=align, va="center",
                    fontsize=body_size, color=body_color, linespacing=1.28, zorder=4)
        elif title:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.7, ls="-", rad=0.0, ms=14):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5, mutation_scale=ms
    )
    ax.add_patch(a)


def make_fig1_sketch():
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(0.5, 0.965, "RecurSwap-Bench: Isolating Genuine Second-Order Recursive Self-Improvement",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0F172A")

    ax.add_patch(FancyBboxPatch((0.015, 0.05), 0.48, 0.86, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2, zorder=1))
    ax.text(0.032, 0.88, "(a) Why Prior Benchmarks Confound Self-Improvement", ha="left", va="center",
            fontsize=11, fontweight="bold", color="#0F172A")

    box(ax, 0.032, 0.56, 0.445, 0.28,
        title="Prior Self-Evolving Benchmarks (Diagonal / Same-Family Evaluation)",
        fc="#FFF7F7", ec="#DC2626", lw=1.4, header_band=(0.062, "#FEE2E2", "#991B1B"))
    box(ax, 0.048, 0.60, 0.12, 0.145, "Evolve\nImprover I_g", "on Task Family F", fc="#FFFFFF", ec="#B91C1C", lw=1.2, title_size=9, body_size=8)
    box(ax, 0.205, 0.60, 0.115, 0.145, "Test on\nSame F", "Shared rules &\nmemorized notes", fc="#FFFFFF", ec="#B91C1C", lw=1.2, title_size=9, body_size=8)
    box(ax, 0.355, 0.60, 0.105, 0.145, "Confounded!", "Cannot separate\nRSI vs. memory", fc="#FEF2F2", ec="#DC2626", lw=1.3, ls="--", title_size=9, body_size=7.8, title_color="#991B1B")
    arrow(ax, 0.172, 0.672, 0.201, 0.672, color="#B91C1C")
    arrow(ax, 0.324, 0.672, 0.351, 0.672, color="#B91C1C")

    box(ax, 0.032, 0.08, 0.445, 0.44,
        title="RecurSwap-Bench (Off-Diagonal Cold-Start Improver Swap)",
        fc="#F0F9FF", ec="#0369A1", lw=1.5, header_band=(0.062, "#E0F2FE", "#075985"))

    box(ax, 0.048, 0.265, 0.175, 0.17, "Outer Meta-Train", "4 Disjoint Domains\nEvolve I_0 -> I_1 -> I_G", fc="#FFFFFF", ec="#0284C7", lw=1.3, title_size=9.2, body_size=8.2)
    ax.plot([0.246, 0.246], [0.245, 0.445], color="#B45309", lw=2.0, ls="--", zorder=4)
    ax.text(0.246, 0.425, "FROZEN\nSWAP", ha="center", va="center", fontsize=7.8, fontweight="bold",
            color="#92400E", bbox=dict(boxstyle="round,pad=0.2", fc="#FEF3C7", ec="#D97706", lw=1.0), zorder=5)
    box(ax, 0.272, 0.265, 0.188, 0.17, "Cold-Start Unseen F*", "Reset Solver S_0 (empty)\nInner Adapt (<= B_in tok)", fc="#FFFFFF", ec="#0F766E", lw=1.3, title_size=9.2, body_size=8.2)
    arrow(ax, 0.227, 0.35, 0.268, 0.35, color="#0369A1", lw=1.9)

    box(ax, 0.048, 0.105, 0.412, 0.12,
        title="Off-Diagonal Criterion:  Delta_2nd(g) = Score(I_g -> S_0, F*) - Score(I_0 -> S_0, F*)",
        body="Zero shared domain vocabulary or playbooks  |  Equal inner tokens  |  1,000 sealed items",
        fc="#ECFDF5", ec="#059669", lw=1.3, title_size=8.1, body_size=7.7, title_color="#065F46")
    arrow(ax, 0.366, 0.262, 0.366, 0.228, color="#059669", lw=1.8)

    ax.add_patch(FancyBboxPatch((0.515, 0.05), 0.47, 0.86, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2, zorder=1))
    ax.text(0.532, 0.88, "(b) 24 Multi-Domain Families & Three Diagnostic Axes", ha="left", va="center",
            fontsize=11, fontweight="bold", color="#0F172A")

    box(ax, 0.532, 0.72, 0.436, 0.12,
        title="Meta-Train (4 Families · 4 Domains)",
        body="Medicine (Prior Auth) · Law (Editorial) · Finance (Credit) · Science (Biosafety)",
        fc="#EFF6FF", ec="#2563EB", lw=1.2, title_size=9.2, body_size=8.1, title_color="#1E40AF")
    box(ax, 0.532, 0.575, 0.436, 0.12,
        title="Meta-Test ID (8 Unseen Families · 400 Sealed Items)",
        body="Pharma Dosing · Acid-Base · Contract Remedy · Privacy · Margin · AML · Chem Hazard · Wildfire",
        fc="#F0FDFA", ec="#0D9488", lw=1.2, title_size=9.2, body_size=7.9, title_color="#115E59")
    box(ax, 0.532, 0.43, 0.436, 0.12,
        title="Meta-Test OOD (6 Unseen Families · 300 Sealed Items)",
        body="Narratology JSON · Philology · Pragmatics JSON · Cyber IE · Pharmacovig IE · Executable Policy-DSL",
        fc="#F5F3FF", ec="#7C3AED", lw=1.2, title_size=9.2, body_size=7.8, title_color="#5B21B6")
    box(ax, 0.532, 0.285, 0.436, 0.12,
        title="Meta-Test Real Public NLP (6 Datasets · 300 Sealed Items)",
        body="LegalBench (Hearsay, Lobbying) · ContractNLI · PubMedQA · Twitter FinNews · TweetEval Irony",
        fc="#FFFBEB", ec="#D97706", lw=1.2, title_size=9.2, body_size=7.9, title_color="#92400E")

    box(ax, 0.532, 0.08, 0.136, 0.17, "Axis 1:\n5-Tier Ladder", "T0 Zero-Shot\nT1 SC@5 · T2 Notes\nT3 1st-Ord · T4 2nd-Ord", fc="#FFFFFF", ec="#475569", lw=1.2, title_size=8.6, body_size=7.4)
    box(ax, 0.682, 0.08, 0.136, 0.17, "Axis 2:\n6 Feedback Regimes", "Oracle-Rich -> Binary\nNoisy -> Self-Verified\n-> Null (Goodhart)", fc="#FFFFFF", ec="#475569", lw=1.2, title_size=8.6, body_size=7.4)
    box(ax, 0.832, 0.08, 0.136, 0.17, "Axis 3:\nLinguistic Forensics", "Domain Leaks\nLevel Confusion\nRole Conflation · Bloat", fc="#FFFFFF", ec="#475569", lw=1.2, title_size=8.6, body_size=7.4)

    out_path = os.path.join(OUT_DIR, "sketch_fig1_intro.png")
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close()
    print("Saved:", out_path)


def make_fig2_sketch():
    fig, ax = plt.subplots(figsize=(14, 6.6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(0.5, 0.965, "RecurSwap-Bench Evaluation Engine & Diagnostic-Regularized Meta-Evolution (DiagReg)",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")

    ax.add_patch(FancyBboxPatch((0.015, 0.36), 0.34, 0.56, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor="#F8FAFC", edgecolor="#2563EB", lw=1.4, zorder=1))
    ax.text(0.03, 0.895, "Stage 1: Outer Meta-Evolution (Meta-Train Only)", ha="left", va="center",
            fontsize=10.3, fontweight="bold", color="#1E3A8A")

    box(ax, 0.032, 0.745, 0.305, 0.115, "Meta-Architect Proposal (g -> g+1)",
        "Co-evolves Meta-Prompt I_g (NL) + Control JSON C_g", fc="#FFFFFF", ec="#2563EB", lw=1.2, title_size=9, body_size=8)
    box(ax, 0.032, 0.57, 0.305, 0.13, "DiagReg Linguistic Gate (Anti-Collapse)",
        "Screens: (1) Domain Leaks  (2) Level Confusion\n(3) Role Conflation  (4) Instruction Bloat",
        fc="#EFF6FF", ec="#1D4ED8", lw=1.3, title_size=9, body_size=7.9, title_color="#1E3A8A")
    box(ax, 0.032, 0.385, 0.305, 0.135, "Meta-Train Validation & RSI Tax Ledger",
        "Inner run on 4 train families (dev -> val split)\nAccept iff val improves; log exact outer token tax",
        fc="#FFFFFF", ec="#2563EB", lw=1.2, title_size=9, body_size=7.9)
    arrow(ax, 0.185, 0.742, 0.185, 0.703, color="#1D4ED8")
    arrow(ax, 0.185, 0.567, 0.185, 0.523, color="#1D4ED8")
    arrow(ax, 0.030, 0.45, 0.030, 0.80, color="#1D4ED8", rad=-0.22, ls="--")

    ax.add_patch(FancyBboxPatch((0.39, 0.36), 0.35, 0.56, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor="#F0FDFA", edgecolor="#0F766E", lw=1.4, zorder=1))
    ax.text(0.405, 0.895, "Stage 2: Cold-Start Inner Adaptation (Unseen F*)", ha="left", va="center",
            fontsize=10.3, fontweight="bold", color="#115E59")

    arrow(ax, 0.358, 0.64, 0.388, 0.64, color="#B45309", lw=2.3)
    ax.text(0.373, 0.72, "Freeze\n(I_g, C_g)", ha="center", va="center", fontsize=7.6, fontweight="bold",
            color="#92400E", bbox=dict(boxstyle="round,pad=0.18", fc="#FEF3C7", ec="#D97706", lw=1.0), zorder=6)

    box(ax, 0.408, 0.75, 0.314, 0.105, "Cold-Start Seed Solver S_0",
        "Empty Playbook P_0 + Public Policy of Unseen F*", fc="#FFFFFF", ec="#0D9488", lw=1.2, title_size=9, body_size=8)
    box(ax, 0.408, 0.585, 0.314, 0.12, "Feedback Channel (Track B: 6 Regimes)",
        "R1 Rich · R2 NL-Hint · R3 Binary · R4 Noisy · R5 Self · R6 Null",
        fc="#FFFBEB", ec="#D97706", lw=1.2, title_size=8.8, body_size=7.6, title_color="#92400E")
    box(ax, 0.408, 0.385, 0.314, 0.155, "Frozen Improver (I_g, C_g) Updates P_t",
        "Strict Iso-Token Cap B_in (prompt+comp+reason)\nControl C_g: view, beam/patch, elimination, gate",
        fc="#FFFFFF", ec="#0F766E", lw=1.3, title_size=9, body_size=7.9)
    arrow(ax, 0.565, 0.747, 0.565, 0.708, color="#0F766E")
    arrow(ax, 0.565, 0.582, 0.565, 0.543, color="#0F766E")
    arrow(ax, 0.724, 0.46, 0.724, 0.80, color="#0F766E", rad=0.20, ls="--")

    ax.add_patch(FancyBboxPatch((0.77, 0.36), 0.215, 0.56, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor="#FAF5FF", edgecolor="#7C3AED", lw=1.4, zorder=1))
    ax.text(0.785, 0.895, "Stage 3: Sealed Audit", ha="left", va="center",
            fontsize=10.3, fontweight="bold", color="#5B21B6")

    arrow(ax, 0.742, 0.46, 0.768, 0.64, color="#7C3AED", lw=2.0)

    box(ax, 0.785, 0.72, 0.185, 0.135, "Sealed Test Split",
        "20 Unseen Families\n1,000 Frozen Items\nDeterministic Scorer", fc="#FFFFFF", ec="#7C3AED", lw=1.2, title_size=9, body_size=7.9)
    box(ax, 0.785, 0.545, 0.185, 0.14, "Second-Order Metrics",
        "Delta_2nd(g) · Churn\nGoodhart Gap G\nBreak-Even N*", fc="#FFFFFF", ec="#7C3AED", lw=1.2, title_size=9, body_size=7.9)
    box(ax, 0.785, 0.385, 0.185, 0.125, "Cross-Backbone Swap",
        "6 Models (Closed+Open)\nMeta-Transfer Matrix", fc="#FFFFFF", ec="#7C3AED", lw=1.2, title_size=8.8, body_size=7.8)
    arrow(ax, 0.878, 0.717, 0.878, 0.688, color="#7C3AED")
    arrow(ax, 0.878, 0.542, 0.878, 0.513, color="#7C3AED")

    ax.add_patch(FancyBboxPatch((0.015, 0.04), 0.97, 0.28, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor="#F8FAFC", edgecolor="#64748B", lw=1.3, zorder=1))
    ax.text(0.032, 0.29, "5-Tier Causal Attribution Ladder (Eliminating Inference-Compute, Memory, and First-Order Confounds)",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color="#0F172A")

    tiers = [
        ("T0: Zero-Shot", "Seed Solver S_0\nNo adaptation\nBase floor", "#F1F5F9", "#64748B"),
        ("T1: Compute SC@5", "5x Inference scaling\nZero evolution\nCompute control", "#F1F5F9", "#64748B"),
        ("T2: Bounded Notes", "Episodic failure log\nNo rule synthesis\nMemory control", "#FEF9C3", "#CA8A04"),
        ("T3: 1st-Order Fixed", "I_0, ACE, ETGPO, RRSI\nFixed improver\nObject-level RSI", "#E0F2FE", "#0284C7"),
        ("T4: 2nd-Order Evolved", "TextSelf, Hybrid, DiagReg\nvs. Human Expert ceiling\nMeta-level RSI", "#DCFCE7", "#15803D"),
    ]
    w_t = 0.172
    gap = 0.02
    x0 = 0.032
    for i, (tt, tb, fc, ec) in enumerate(tiers):
        xi = x0 + i * (w_t + gap)
        box(ax, xi, 0.068, w_t, 0.19, tt, tb, fc=fc, ec=ec, lw=1.4, title_size=9.1, body_size=8.0)
        if i < len(tiers) - 1:
            arrow(ax, xi + w_t + 0.002, 0.163, xi + w_t + gap - 0.002, 0.163, color="#475569", lw=1.6)

    out_path = os.path.join(OUT_DIR, "sketch_fig2_method.png")
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close()
    print("Saved:", out_path)


if __name__ == "__main__":
    make_fig1_sketch()
    make_fig2_sketch()
