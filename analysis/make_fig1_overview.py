#!/usr/bin/env python3
"""Generate Figure 1: RecurSwap-Bench Architecture & Off-Diagonal Causal Audit Diagram."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.2, tc="#0F172A",
        fs=8.0, bold=False, subtext=None, subfs=6.8, subcolor="#475569", radius=0.014, ha="center"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2 if ha == "center" else x + 0.012
    if subtext:
        ax.text(cx, y + h * 0.66, text, ha=ha, va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc, zorder=4)
        ax.text(cx, y + h * 0.28, subtext, ha=ha, va="center", fontsize=subfs,
                color=subcolor, zorder=4, linespacing=1.18)
    else:
        ax.text(cx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc, zorder=4, linespacing=1.18)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.4, rad=0.0, ls="-", label=None, lx=None, ly=None, lfs=7.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                label, ha="center", va="center", fontsize=lfs, color=color,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                zorder=6)


def main():
    fig, ax = plt.subplots(figsize=(13.2, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # --- Panel Backgrounds ---
    # Panel A: Outer Meta-Evolution on Meta-Train
    p1 = FancyBboxPatch((0.01, 0.06), 0.30, 0.86, boxstyle="round,pad=0.008,rounding_size=0.018",
                        fc="#EFF6FF", ec="#2563EB", lw=1.3, zorder=1)
    ax.add_patch(p1)
    ax.text(0.16, 0.895, "(A) Outer 2nd-Order Meta-Evolution", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#1D4ED8", zorder=4)
    ax.text(0.16, 0.855, "Strictly confined to 4 Meta-Train domains", ha="center", va="center",
            fontsize=7.3, color="#3B82F6", zorder=4)

    # Panel B: Cold-Start Off-Diagonal Swap onto 20 Unseen Families
    p2 = FancyBboxPatch((0.335, 0.06), 0.385, 0.86, boxstyle="round,pad=0.008,rounding_size=0.018",
                        fc="#F0FDF4", ec="#15803D", lw=1.3, zorder=1)
    ax.add_patch(p2)
    ax.text(0.527, 0.895, "(B) Off-Diagonal Cold-Start Swap (Track A)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#166534", zorder=4)
    ax.text(0.527, 0.855, "Reset solver to blank S₀ • Strict iso-token cap B • 1,000 sealed items",
            ha="center", va="center", fontsize=7.3, color="#15803D", zorder=4)

    # Panel C: 5-Tier Causal Ladder + Track B Feedback Regimes
    p3 = FancyBboxPatch((0.745, 0.06), 0.245, 0.86, boxstyle="round,pad=0.008,rounding_size=0.018",
                        fc="#FFF7ED", ec="#C2410C", lw=1.3, zorder=1)
    ax.add_patch(p3)
    ax.text(0.867, 0.895, "(C) Causal Controls & Track B", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#9A3412", zorder=4)
    ax.text(0.867, 0.855, "Confounder isolation & Goodhart audit", ha="center", va="center",
            fontsize=7.3, color="#C2410C", zorder=4)

    # --- Inside Panel A ---
    box(ax, 0.03, 0.70, 0.26, 0.115, "Meta-Train Pool (4 Domains)",
        subtext="Medicine • Law • Finance • Science\n(dev=24, val=30 each; zero test access)",
        fc="#FFFFFF", ec="#60A5FA", bold=True, fs=7.8)

    # Generation chain I0 -> I1 -> I2 -> I3
    g_labels = [("I₀", "Seed"), ("I₁", "Gen 1"), ("I₂", "Gen 2"), ("I₃", "Gen 3")]
    gx = [0.032, 0.098, 0.164, 0.230]
    gcolors = ["#E2E8F0", "#DBEAFE", "#BFDBFE", "#93C5FD"]
    for x0, (gl, gs), fc in zip(gx, g_labels, gcolors):
        box(ax, x0, 0.50, 0.056, 0.125, gl, subtext=gs, fc=fc, ec="#1D4ED8", bold=True, fs=8.8, subfs=6.5)
    for i in range(3):
        arrow(ax, gx[i] + 0.058, 0.562, gx[i + 1] - 0.002, 0.562, color="#1D4ED8", lw=1.3)

    box(ax, 0.03, 0.30, 0.26, 0.145, "Evolved Improver Genome I_g",
        subtext="• TextSelf: NL meta-prompt only\n• HybridSelf: NL + JSON control policy\n• DiagReg: Level-sep + anti-leak guard",
        fc="#FFFFFF", ec="#2563EB", bold=True, fs=7.7, subfs=6.7, ha="left")
    arrow(ax, 0.16, 0.70, 0.16, 0.63, color="#2563EB", lw=1.2)
    arrow(ax, 0.16, 0.50, 0.16, 0.45, color="#2563EB", lw=1.2)

    box(ax, 0.03, 0.10, 0.26, 0.14, "Outer RSI Tax & Linguistics",
        subtext="Charge ALL train+val+reasoning tokens\nAudit: Domain Leaks, Level Confusion,\nPrompt Bloat, Causal Operators",
        fc="#FEF2F2", ec="#DC2626", tc="#991B1B", bold=True, fs=7.6, subfs=6.6)
    arrow(ax, 0.16, 0.30, 0.16, 0.245, color="#DC2626", lw=1.1, ls="--")

    # --- Cross-Panel Swap Arrow (A -> B) ---
    arrow(ax, 0.292, 0.562, 0.352, 0.67, color="#0F766E", lw=2.0, rad=-0.12,
          label="Freeze I_g\n& Swap", lx=0.322, ly=0.675, lfs=6.9)

    # --- Inside Panel B ---
    box(ax, 0.355, 0.62, 0.165, 0.18, "Cold-Start Inner Loop",
        subtext="Reset solver → blank S₀\nRun frozen I_g on dev\nHard token cap B_inner\n(incl. reasoning tokens)",
        fc="#FFFFFF", ec="#15803D", bold=True, fs=7.8, subfs=6.7)

    box(ax, 0.545, 0.62, 0.155, 0.18, "Adapted Solver S^(I_g)",
        subtext="Playbook / decision tree\nEvaluated ONCE on\nfrozen sealed test\n(0 LLM-as-a-Judge!)",
        fc="#DCFCE7", ec="#15803D", bold=True, fs=7.7, subfs=6.7)
    arrow(ax, 0.522, 0.71, 0.544, 0.71, color="#15803D", lw=1.5)

    # 3 Unseen Meta-Test Tiers
    box(ax, 0.355, 0.38, 0.345, 0.175, "20 Unseen Meta-Test Families (1,000 Sealed Items)",
        subtext="• Meta-Test-ID (8 fams, 400): New Med/Law/Fin/Sci mechanisms\n"
                "• Meta-Test-OOD (6 fams, 300): Literature, Philology, Pragmatics, JSON IE, Policy-DSL\n"
                "• Meta-Test-Real (6 fams, 300): LegalBench, ContractNLI, PubMedQA, FinNews, Irony",
        fc="#FFFFFF", ec="#16A34A", bold=True, fs=7.6, subfs=6.4, ha="left")
    arrow(ax, 0.622, 0.62, 0.59, 0.558, color="#15803D", lw=1.3)
    arrow(ax, 0.435, 0.558, 0.435, 0.62, color="#15803D", lw=1.1, ls=":")

    # Core Metrics Strip
    box(ax, 0.355, 0.10, 0.345, 0.22, "Off-Diagonal Diagnostic Metrics (Paired Bootstrap 95% CI)",
        subtext="1. Off-Diagonal Meta-Gain:  Δ_meta(g; B) = u(S^(I_g)) − u(S^(I_0))\n"
                "2. Multi-Gen Slope & Collapse:  g = 0 → 1 → 2 → 3  across 3 seeds\n"
                "3. Item Transitions:  Recoveries (0→1), Regressions (1→0), Churn\n"
                "4. Amortization Horizon N*:  Unseen families to pay off Outer RSI Tax",
        fc="#ECFDF5", ec="#047857", tc="#064E3B", bold=True, fs=7.6, subfs=6.5, ha="left")
    arrow(ax, 0.527, 0.38, 0.527, 0.323, color="#047857", lw=1.4)

    # --- Inside Panel C ---
    tiers = [
        ("T0: Zero-Shot S₀", "#F1F5F9", "#64748B"),
        ("T1: Compute SC@k (No Evo)", "#E2E8F0", "#475569"),
        ("T2: Bounded Notes (SRN)", "#FEF3C7", "#B45309"),
        ("T3: 1st-Order (I₀, ACE, ETGPO, RRSI)", "#FFEDD5", "#C2410C"),
        ("T4: 2nd-Order Swap (I₁..I₃ + I_exp)", "#DCFCE7", "#15803D"),
    ]
    y_top = 0.755
    for label, fc, ec in tiers:
        box(ax, 0.76, y_top, 0.215, 0.058, label, fc=fc, ec=ec, tc="#0F172A", fs=6.9, bold=("T4" in label))
        y_top -= 0.068

    box(ax, 0.76, 0.10, 0.215, 0.31, "Track B: 6 Feedback Regimes",
        subtext="R1: Oracle-Rich (gold shown)\n"
                "R2: NL-Diagnostic (hint only)\n"
                "R3: Oracle-Binary (pass/fail)\n"
                "R4: Weak-Proxy (25% noise)\n"
                "R5: Self-Verified (no oracle)\n"
                "R0: Null-Shuffled (Prop. 1)\n"
                "→ Goodhart Gap: r̂_dev − u_test",
        fc="#FFFBEB", ec="#D97706", tc="#92400E", bold=True, fs=7.3, subfs=6.35, ha="left")

    # Bottom Caption Banner inside figure? No — keep clean ACL caption in LaTeX!
    ax.text(0.50, 0.968, "RecurSwap-Bench: Isolating Second-Order Recursive Self-Improvement via Off-Diagonal Cold-Start Swaps",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F172A")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "figures")
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, "fig1_overview.pdf")
    png_path = os.path.join(out_dir, "fig1_overview.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=260)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
