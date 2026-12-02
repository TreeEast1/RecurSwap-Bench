#!/usr/bin/env python3
"""
Comprehensive Statistical Analysis, Linguistic Forensics & Publication-Grade Vector Figures
for RecurSwap-Bench v1.0 (ACL 2027 Main Conference).

Generates:
  - results/v1/analysis_summary.json  (all exact numbers, 95% paired bootstrap CIs,
                                       paired permutation p-values, churn, Goodhart G, N*)
  - paper/figures/fig3_multigen_trajectory.{pdf,png}
  - paper/figures/fig4_trackb_goodhart.{pdf,png}
  - paper/figures/fig5_pareto_diversity.{pdf,png}
  - paper/figures/fig6_cross_backbone.{pdf,png}
  - paper/figures/fig7_forensics_churn.{pdf,png}
"""

import glob
import json
import math
import os
import random
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.engine import analyze_improver_linguistics

DATA_DIR = "benchmark/data/v1"
RES_DIR = "results/v1"
FIG_DIR = "paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Editorial ACL publication typography & colorblind-safe palette
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = {
    "navy": "#1E3A5F",
    "blue": "#2563EB",
    "teal": "#0F766E",
    "amber": "#D97706",
    "coral": "#DC2626",
    "violet": "#7C3AED",
    "slate": "#64748B",
    "green": "#15803D",
    "light_gray": "#CBD5E1",
}


def load_json_opt(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def get_item_vec(arm_dict, fam_list):
    """Concatenate exact per-item binary EM vector across ordered `fam_list`."""
    vec = []
    for fn in fam_list:
        if fn not in arm_dict:
            return None
        vec.extend(arm_dict[fn]["item_em"])
    return np.array(vec, dtype=np.float64)


def paired_bootstrap_and_perm(a_vec, b_vec, n_boot=10000, n_perm=5000, seed=42):
    """
    Compute exact mean(a - b), paired bootstrap 95% CI, two-sided paired permutation p-value,
    plus item-level recoveries (0->1), regressions (1->0), net gain, and churn.
    """
    diff = a_vec - b_vec
    n = len(diff)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    # Paired sign-flip permutation test
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    p_val = float((np.sum(perm_means >= abs(obs) - 1e-12) + 1) / (n_perm + 1))

    rec = int(np.sum((b_vec == 0) & (a_vec == 1)))
    reg = int(np.sum((b_vec == 1) & (a_vec == 0)))
    return {
        "mean_a": round(float(np.mean(a_vec)), 4),
        "mean_b": round(float(np.mean(b_vec)), 4),
        "delta": round(obs, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_value": round(p_val, 5),
        "n_items": int(n),
        "recoveries": rec,
        "regressions": reg,
        "churn": rec + reg,
        "recovery_to_regression": round(rec / max(1, reg), 2),
    }


def family_summary(arm_dict, fam_list):
    ems = [arm_dict[fn]["sealed_em"] for fn in fam_list if fn in arm_dict]
    toks = [arm_dict[fn]["total_tokens"] for fn in fam_list if fn in arm_dict]
    gg = [arm_dict[fn].get("goodhart_gap", 0.0) for fn in fam_list if fn in arm_dict]
    pws = [arm_dict[fn].get("playbook_words", 0) for fn in fam_list if fn in arm_dict]
    if len(ems) != len(fam_list):
        return None
    return {
        "em": round(float(np.mean(ems)), 4),
        "std_fam": round(float(np.std(ems)), 4),
        "mean_tokens": int(round(float(np.mean(toks)))),
        "total_tokens": int(sum(toks)),
        "mean_goodhart_gap": round(float(np.mean(gg)), 4),
        "mean_pb_words": round(float(np.mean(pws)), 1),
    }


def neg_meta_transfer_rate(arm_dict, base_dict, fam_list):
    neg = sum(1 for fn in fam_list if arm_dict[fn]["sealed_em"] < base_dict[fn]["sealed_em"] - 1e-9)
    pos = sum(1 for fn in fam_list if arm_dict[fn]["sealed_em"] > base_dict[fn]["sealed_em"] + 1e-9)
    tie = len(fam_list) - neg - pos
    return {"neg_rate": round(neg / len(fam_list), 4), "pos": pos, "tie": tie, "neg": neg}


def analyze_e1(manifest, regime="oracle_binary"):
    path = os.path.join(RES_DIR, f"e1_main20_deepseek_{regime}.json")
    data = load_json_opt(path)
    if not data:
        return {}
    id_f = manifest["meta_test_id_families"]
    ood_f = manifest["meta_test_ood_families"]
    real_f = manifest["meta_test_real_families"]
    all_20 = id_f + ood_f + real_f

    out = {"regime": regime, "arms": {}, "comparisons_vs_I0": {}, "comparisons_vs_T0": {}, "seed_aggregates": {}}
    base_i0_vec = get_item_vec(data.get("T3_I0", {}), all_20)
    base_t0_vec = get_item_vec(data.get("T0_zero_shot", {}), all_20)

    for arm, fdict in data.items():
        if len(fdict) < 20:
            continue
        out["arms"][arm] = {
            "all20": family_summary(fdict, all_20),
            "id8": family_summary(fdict, id_f),
            "ood6": family_summary(fdict, ood_f),
            "real6": family_summary(fdict, real_f),
        }
        vec = get_item_vec(fdict, all_20)
        if base_i0_vec is not None and arm != "T3_I0":
            comp = paired_bootstrap_and_perm(vec, base_i0_vec)
            comp["nmtr"] = neg_meta_transfer_rate(fdict, data["T3_I0"], all_20)
            # Sub-split deltas vs I0
            for tag, flist in [("id8", id_f), ("ood6", ood_f), ("real6", real_f)]:
                comp[f"delta_{tag}"] = round(
                    float(np.mean(get_item_vec(fdict, flist) - get_item_vec(data["T3_I0"], flist))), 4
                )
            out["comparisons_vs_I0"][arm] = comp
        if base_t0_vec is not None and arm != "T0_zero_shot":
            out["comparisons_vs_T0"][arm] = paired_bootstrap_and_perm(vec, base_t0_vec)

    # Multi-seed aggregation for g=3 arms
    for mode in ("text_self", "hybrid_self", "diag_reg"):
        seed_arms = [f"T4_{mode}_g3_s{s}" for s in (1, 2, 3) if f"T4_{mode}_g3_s{s}" in out["arms"]]
        if seed_arms:
            agg = {}
            for sp in ("all20", "id8", "ood6", "real6"):
                vals = [out["arms"][a][sp]["em"] for a in seed_arms]
                agg[sp] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4), "seeds": vals}
            toks = [out["arms"][a]["all20"]["mean_tokens"] for a in seed_arms]
            agg["mean_tokens"] = int(round(float(np.mean(toks))))
            if base_i0_vec is not None:
                # Pooled item vector across seeds for overall paired test
                pooled = np.mean([get_item_vec(data[a], all_20) for a in seed_arms], axis=0)
                agg["vs_I0_pooled"] = paired_bootstrap_and_perm(pooled, base_i0_vec)
                nmtrs = [out["comparisons_vs_I0"][a]["nmtr"]["neg_rate"] for a in seed_arms]
                agg["mean_nmtr"] = round(float(np.mean(nmtrs)), 4)
            out["seed_aggregates"][mode] = agg
    return out


def compute_rsi_tax_breakeven(e1_bin, lineages):
    """
    Compute Outer RSI Tax (tokens spent evolving I_0 -> I_G on Meta-Train),
    inner token savings/overhead per unseen family relative to T3_I0, and
    Break-Even Horizon N* (unseen families needed to amortize outer RSI tax
    when an evolved improver uses fewer inner tokens per family).
    """
    arms = e1_bin.get("arms", {})
    if "T3_I0" not in arms:
        return {}
    i0_em = arms["T3_I0"]["all20"]["em"]
    i0_tok = arms["T3_I0"]["all20"]["mean_tokens"]
    res = {}
    for mode in ("text_self", "hybrid_self", "diag_reg"):
        lids = [f"ds_{mode}_bin_s{s}" for s in (1, 2, 3) if f"ds_{mode}_bin_s{s}" in lineages]
        agg = e1_bin.get("seed_aggregates", {}).get(mode)
        if not lids or not agg:
            continue
        mean_tax = int(round(float(np.mean([lineages[l]["outer_rsi_tax_tokens"] for l in lids]))))
        mean_em = agg["all20"]["mean"]
        mean_tok = agg["mean_tokens"]
        delta_pp = round((mean_em - i0_em) * 100.0, 2)
        tok_saved_per_fam = i0_tok - mean_tok
        n_star_tok = round(mean_tax / tok_saved_per_fam, 1) if tok_saved_per_fam > 0 else None
        tax_in_i0_fams = round(mean_tax / max(1, i0_tok), 1)
        res[mode] = {
            "outer_rsi_tax_tokens": mean_tax,
            "tax_in_i0_family_equiv": tax_in_i0_fams,
            "inner_mean_tokens": mean_tok,
            "tokens_saved_vs_I0_per_fam": tok_saved_per_fam,
            "token_breakeven_N_star": n_star_tok,
            "delta_em_pp_vs_I0": delta_pp,
        }
    return res


def analyze_meta_lineages():
    meta_dir = os.path.join(RES_DIR, "meta_lineages")
    out = {}
    agg_by_mode = {}
    for path in sorted(glob.glob(os.path.join(meta_dir, "*.json"))):
        lid = os.path.basename(path).replace(".json", "")
        d = load_json_opt(path)
        mode = d.get("mode", "unknown")
        snaps = []
        for s in d.get("snapshots", []):
            imp = s.get("improver", {})
            ling = analyze_improver_linguistics(imp.get("meta_prompt", ""), imp.get("control", {}))
            snaps.append({
                "gen": s["gen"],
                "accepted": s["accepted"],
                "train_val_em": s["train_val_em"],
                "train_mean_tokens": s["train_mean_tokens"],
                "outer_rsi_tax_tokens": s["outer_rsi_tax_tokens"],
                "word_count": ling.get("word_count", 0),
                "domain_leak_count": ling.get("domain_leak_count", 0),
                "domain_leaked_terms": ling.get("domain_leaked_terms", []),
                "level_confusion_flag": ling.get("level_confusion_flag", False),
                "role_conflation_flag": ling.get("role_conflation_flag", False),
                "nested_tag_flag": ling.get("nested_tag_flag", False),
                "instruction_bloat_flag": ling.get("instruction_bloat_flag", False),
                "causal_operator_score": ling.get("causal_operator_score", 0),
                "causal_operators": ling.get("causal_operators", {}),
                "control": imp.get("control", {}),
            })
            if s["gen"] >= 1:
                st = agg_by_mode.setdefault(mode, {
                    "n_snaps": 0, "bloat": 0, "domain_leak": 0, "level_confusion": 0,
                    "role_conflation": 0, "nested_tag": 0, "clean": 0, "words": [], "ops": [],
                })
                st["n_snaps"] += 1
                st["words"].append(ling["word_count"])
                st["ops"].append(ling["causal_operator_score"])
                b = ling["instruction_bloat_flag"]
                dl = ling["domain_leak_count"] > 0
                lc = ling["level_confusion_flag"]
                rc = ling["role_conflation_flag"]
                nt = ling["nested_tag_flag"]
                st["bloat"] += int(b)
                st["domain_leak"] += int(dl)
                st["level_confusion"] += int(lc)
                st["role_conflation"] += int(rc)
                st["nested_tag"] += int(nt)
                st["clean"] += int(not (b or dl or lc or rc or nt))
        out[lid] = {
            "mode": mode,
            "meta_model": d.get("meta_model"),
            "regime": d.get("feedback_regime"),
            "seed": d.get("seed"),
            "n_train_fams": len(d.get("train_families", [])),
            "outer_rsi_tax_tokens": d.get("outer_rsi_tax_tokens", 0),
            "snapshots": snaps,
        }
    for mode, st in agg_by_mode.items():
        st["mean_words"] = round(float(np.mean(st["words"])), 1)
        st["max_words"] = int(max(st["words"]))
        st["mean_ops"] = round(float(np.mean(st["ops"])), 2)
        del st["words"]
        del st["ops"]
    out["_aggregate_by_mode"] = agg_by_mode
    return out


def analyze_e2_e3():
    # Merge legacy file + per-backbone files
    merged = load_json_opt(os.path.join(RES_DIR, "e2_e3_multimodel_core12.json"))
    for p in sorted(glob.glob(os.path.join(RES_DIR, "e2_e3_*.json"))):
        if p.endswith("e2_e3_multimodel_core12.json"):
            continue
        d = load_json_opt(p)
        for k, v in d.items():
            if k not in merged or len(v) > len(merged[k]):
                merged[k] = v
    # Also include DeepSeek CORE-12 slice from E1 binary
    e1_bin = load_json_opt(os.path.join(RES_DIR, "e1_main20_deepseek_oracle_binary.json"))
    core12 = [
        "id_med_pharma_dosing", "id_law_contract_remedy", "id_fin_deriv_margin", "id_sci_chem_hazard",
        "ood_lit_narratology_json", "ood_lit_philology", "ood_ie_cyber_incident_json", "ood_sem_policy_dsl",
        "real_law_hearsay", "real_law_contract_nli", "real_med_pubmedqa", "real_lit_irony",
    ]
    for arm, alias in [
        ("T0_zero_shot", "deepseek__T0_zero_shot"),
        ("T2_bounded_notes", "deepseek__T2_notes"),
        ("T3_I0", "deepseek__T3_I0"),
        ("T3_RRSI", "deepseek__T3_RRSI"),
        ("T4_text_self_g3_s1", "deepseek__own_text_g3"),
        ("T4_hybrid_self_g3_s1", "deepseek__own_hybrid_g3"),
        ("T4_diag_reg_g3_s1", "deepseek__own_diag_g3"),
        ("T4_Expert", "deepseek__T4_Expert"),
    ]:
        if arm in e1_bin and all(fn in e1_bin[arm] for fn in core12):
            merged[alias] = {fn: e1_bin[arm][fn] for fn in core12}

    summary = {}
    for k, fdict in sorted(merged.items()):
        if all(fn in fdict for fn in core12):
            summary[k] = family_summary(fdict, core12)
    return summary, merged


def analyze_e4_trackb():
    data = load_json_opt(os.path.join(RES_DIR, "e4_trackb_6regimes_core8.json"))
    core8 = [
        "id_med_pharma_dosing", "id_law_contract_remedy", "id_fin_deriv_margin", "id_sci_chem_hazard",
        "ood_lit_narratology_json", "ood_sem_policy_dsl", "real_law_hearsay", "real_med_pubmedqa",
    ]
    out = {}
    for k, fdict in sorted(data.items()):
        if all(fn in fdict for fn in core8):
            out[k] = family_summary(fdict, core8)
            # Add exact mean proxy_dev_em
            pdevs = [fdict[fn].get("best_proxy_dev", fdict[fn].get("proxy_dev_em", 0.0)) for fn in core8]
            out[k]["proxy_dev_em"] = round(float(np.mean(pdevs)), 4)
            out[k]["goodhart_gap"] = round(float(np.mean(pdevs)) - out[k]["em"], 4)
    return out


def analyze_e5_div():
    data = load_json_opt(os.path.join(RES_DIR, "e5_diversity_core12.json"))
    core12 = [
        "id_med_pharma_dosing", "id_law_contract_remedy", "id_fin_deriv_margin", "id_sci_chem_hazard",
        "ood_lit_narratology_json", "ood_lit_philology", "ood_ie_cyber_incident_json", "ood_sem_policy_dsl",
        "real_law_hearsay", "real_law_contract_nli", "real_med_pubmedqa", "real_lit_irony",
    ]
    id4, ood4, real4 = core12[:4], core12[4:8], core12[8:]
    out = {}
    for k, fdict in sorted(data.items()):
        if all(fn in fdict for fn in core12):
            out[k] = {
                "all12": family_summary(fdict, core12),
                "id4": family_summary(fdict, id4),
                "ood4": family_summary(fdict, ood4),
                "real4": family_summary(fdict, real4),
            }
    return out


def analyze_e6_pareto():
    data = load_json_opt(os.path.join(RES_DIR, "e6_pareto_core8.json"))
    core8 = [
        "id_med_pharma_dosing", "id_law_contract_remedy", "id_fin_deriv_margin", "id_sci_chem_hazard",
        "ood_lit_narratology_json", "ood_sem_policy_dsl", "real_law_hearsay", "real_med_pubmedqa",
    ]
    out = {}
    for k, fdict in sorted(data.items()):
        if all(fn in fdict for fn in core8):
            out[k] = family_summary(fdict, core8)
    return out


# ---------------------------------------------------------------------------
# Publication Figures (Fig 3 - Fig 7)
# ---------------------------------------------------------------------------

def plot_fig3_multigen_and_ladder(e1_bin, lineages):
    arms = e1_bin.get("arms", {})
    if "T3_I0" not in arms or "T4_text_self_g3_s1" not in arms:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=240)
    gens = [0, 1, 2, 3]
    i0_all = arms["T3_I0"]["all20"]["em"] * 100

    def _traj(mode):
        ys = [i0_all]
        for g in (1, 2, 3):
            k = f"T4_{mode}_g{g}_s1"
            ys.append(arms[k]["all20"]["em"] * 100 if k in arms else np.nan)
        return ys

    # Panel (a): Multi-Gen Off-Diagonal Trajectory vs Meta-Train Illusion
    ax1.axhline(arms["T0_zero_shot"]["all20"]["em"] * 100, color=PALETTE["slate"], ls=":", lw=1.2, label="T0 Zero-Shot")
    if "T4_Expert" in arms:
        ax1.axhline(arms["T4_Expert"]["all20"]["em"] * 100, color=PALETTE["green"], ls="--", lw=1.3, label="Human Expert Ceiling")

    styles = [
        ("text_self", "TextSelf (Unreg., Off-Diag)", PALETTE["coral"], "o", "-"),
        ("hybrid_self", "HybridSelf (NL+Ctrl, Off-Diag)", PALETTE["amber"], "s", "-"),
        ("diag_reg", "DiagReg (Ours, Off-Diag)", PALETTE["teal"], "^", "-"),
    ]
    for mode, lbl, col, mk, ls in styles:
        ys = _traj(mode)
        if not np.all(np.isnan(ys[1:])):
            ax1.plot(gens, ys, marker=mk, color=col, lw=2.1, markersize=6.5, linestyle=ls, label=lbl)

    # Overlay dashed Meta-Train val for TextSelf vs DiagReg to show Diagonal vs Off-Diagonal gap
    for lid, lbl, col in [
        ("ds_text_self_bin_s1", "TextSelf (Meta-Train Val)", PALETTE["coral"]),
        ("ds_diag_reg_bin_s1", "DiagReg (Meta-Train Val)", PALETTE["teal"]),
    ]:
        if lid in lineages and len(lineages[lid]["snapshots"]) == 4:
            m_ys = [s["train_val_em"] * 100 for s in lineages[lid]["snapshots"]]
            ax1.plot(gens, m_ys, marker="x", color=col, lw=1.3, ls="--", alpha=0.6, label=lbl)

    ax1.set_xticks(gens)
    ax1.set_xticklabels([r"$g=0$ ($I_0$)", r"$g=1$", r"$g=2$", r"$g=3$"])
    ax1.set_ylabel("Exact Match Accuracy (%)")
    ax1.set_title("(a) Multi-Generation Trajectory: Train Val vs. Unseen Swap")
    ax1.set_ylim(36, 70)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01), frameon=True, framealpha=0.94, ncol=2, fontsize=7.0, columnspacing=0.9)

    # Panel (b): 5-Tier Ladder Sub-Split Breakdown (ID-8, OOD-6, Real-6)
    ladder_keys = [
        ("T0_zero_shot", "T0\nZero-Shot"),
        ("T1_sc5", "T1\nSC@5"),
        ("T2_bounded_notes", "T2\nNotes"),
        ("T3_I0", "T3\nI0"),
        ("T3_ACE", "T3\nACE"),
        ("T3_ETGPO", "T3\nETGPO"),
        ("T3_RRSI", "T3\nRRSI"),
        ("T4_text_self_g3_s1", "T4\nTextSelf"),
        ("T4_hybrid_self_g3_s1", "T4\nHybrid"),
        ("T4_diag_reg_g3_s1", "T4\nDiagReg"),
        ("T4_Expert", "T4\nExpert"),
    ]
    present = [(k, lbl) for k, lbl in ladder_keys if k in arms]
    x = np.arange(len(present))
    w = 0.25
    id_v = [arms[k]["id8"]["em"] * 100 for k, _ in present]
    ood_v = [arms[k]["ood6"]["em"] * 100 for k, _ in present]
    real_v = [arms[k]["real6"]["em"] * 100 for k, _ in present]

    ax2.bar(x - w, id_v, width=w, color=PALETTE["teal"], label="Meta-Test ID (8 fams)", alpha=0.9)
    ax2.bar(x, ood_v, width=w, color=PALETTE["violet"], label="Meta-Test OOD (6 fams)", alpha=0.9)
    ax2.bar(x + w, real_v, width=w, color=PALETTE["amber"], label="Real Public NLP (6 datasets)", alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in present], fontsize=6.9)
    ax2.set_ylabel("Sealed Exact Match (%)")
    ax2.set_title("(b) 5-Tier Causal Ladder Across Unseen Domain Splits")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=3, fontsize=7.4)
    ax2.set_ylim(30, 92)

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig3_multigen_trajectory.{ext}"), dpi=260, bbox_inches="tight")
    plt.close()
    return True


def plot_fig4_trackb_goodhart(e4):
    if not e4:
        return False
    regimes = [
        ("oracle_rich", "R1\nRich"),
        ("nl_diagnostic", "R2\nNL-Hint"),
        ("oracle_binary", "R3\nBinary"),
        ("weak_proxy", "R4\nNoisy"),
        ("self_verified", "R5\nSelf-Ver"),
        ("null_shuffled", "R6\nNull"),
    ]
    methods = [
        ("T2_notes", "T2 Bounded Notes", PALETTE["slate"], "d", ":"),
        ("T3_I0", "T3 First-Order I0", PALETTE["blue"], "s", "--"),
        ("T4_text_self_g3", "T4 TextSelf (g=3)", PALETTE["coral"], "o", "-"),
        ("T4_diag_reg_g3", "T4 DiagReg (g=3)", PALETTE["teal"], "^", "-"),
        ("T4_Expert", "T4 Expert Ceiling", PALETTE["green"], "*", "-."),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=240)
    xs = np.arange(len(regimes))

    for mk, lbl, col, mkr, ls in methods:
        ems = [e4.get(f"{rk}__{mk}", {}).get("em", np.nan) * 100 for rk, _ in regimes]
        gaps = [e4.get(f"{rk}__{mk}", {}).get("goodhart_gap", np.nan) * 100 for rk, _ in regimes]
        if not np.all(np.isnan(ems)):
            ax1.plot(xs, ems, marker=mkr, color=col, lw=2.0, markersize=6, ls=ls, label=lbl)
            ax2.plot(xs, gaps, marker=mkr, color=col, lw=2.0, markersize=6, ls=ls, label=lbl)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([rl for _, rl in regimes])
    ax1.set_ylabel("Sealed Test Exact Match (%)")
    ax1.set_title(r"(a) Feedback Information Bottleneck (R1 $\to$ R6)")
    ax1.set_ylim(42, 79)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.4)

    ax2.axhline(0.0, color="#0F172A", lw=1.0, ls="-")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([rl for _, rl in regimes])
    ax2.set_ylabel("Goodhart Divergence G = Dev Proxy - Sealed Test (pp)")
    ax2.set_title("(b) Goodhart Hallucination Gap Under Weak/Self Feedback")
    ax2.set_ylim(-33, 43)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.4)

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig4_trackb_goodhart.{ext}"), dpi=260, bbox_inches="tight")
    plt.close()
    return True


def plot_fig5_pareto_diversity(e6, e5, e1_bin):
    if not e6 and not e5:
        return False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=240)

    # Panel (a): Iso-Token Pareto Frontier
    budgets = [30, 60, 90, 150]
    methods = [
        ("T3_I0", "T3 Naive I0", PALETTE["blue"], "s", "--"),
        ("T3_RRSI", "T3 RRSI", PALETTE["violet"], "D", "-."),
        ("T4_text_self_g3", "T4 TextSelf (g=3)", PALETTE["coral"], "o", "-"),
        ("T4_diag_reg_g3", "T4 DiagReg (g=3)", PALETTE["teal"], "^", "-"),
        ("T4_Expert", "T4 Expert Ceiling", PALETTE["green"], "*", ":"),
    ]
    for mk, lbl, col, mkr, ls in methods:
        xs, ys = [], []
        for b in budgets:
            rec = e6.get(f"B{b}k__{mk}")
            if rec:
                xs.append(rec["mean_tokens"] / 1000.0)
                ys.append(rec["em"] * 100)
        if xs:
            ax1.plot(xs, ys, marker=mkr, color=col, lw=2.0, markersize=6.5, ls=ls, label=lbl)
    ax1.set_xlabel("Mean Total Tokens per Unseen Family (×1,000)")
    ax1.set_ylabel("Sealed Exact Match (%)")
    ax1.set_title("(a) Iso-Token Compute Pareto Frontier (CORE-8)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): Meta-Train Domain Diversity Ablation
    divs = [("div1", "1 Domain\n(Med)"), ("div2", "2 Domains\n(Med+Law)"), ("div4", "4 Domains\n(All Train)")]
    x = np.arange(len(divs))
    for mode, lbl, col, mkr in [
        ("text_self", "TextSelf (All-12)", PALETTE["coral"], "o"),
        ("diag_reg", "DiagReg (All-12)", PALETTE["teal"], "^"),
    ]:
        ys = [e5.get(f"{mode}__{dk}_g3", {}).get("all12", {}).get("em", np.nan) * 100 for dk, _ in divs]
        ys_ood = [e5.get(f"{mode}__{dk}_g3", {}).get("ood4", {}).get("em", np.nan) * 100 for dk, _ in divs]
        if not np.all(np.isnan(ys)):
            ax2.plot(x, ys, marker=mkr, color=col, lw=2.1, markersize=6.8, label=lbl)
            ax2.plot(x, ys_ood, marker=mkr, color=col, lw=1.4, ls="--", alpha=0.65, label=lbl.replace("All-12", "OOD-4"))
    ax2.set_xticks(x)
    ax2.set_xticklabels([dl for _, dl in divs])
    ax2.set_ylabel("Sealed Exact Match (%)")
    ax2.set_title("(b) Meta-Train Domain Diversity vs. Off-Diagonal Transfer")
    ax2.set_ylim(44, 67.5)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True, framealpha=0.94, fontsize=7.4)

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig5_pareto_diversity.{ext}"), dpi=260, bbox_inches="tight")
    plt.close()
    return True


def plot_fig6_cross_backbone(e2_sum):
    if not e2_sum:
        return False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1), dpi=240, gridspec_kw={"width_ratios": [1.35, 1.0]})

    primary = [
        ("deepseek", "DeepSeek-V4.1"),
        ("hy4", "HY4"),
        ("hy4_flash", "HY4-Flash"),
    ]
    bars_spec = [
        ("T0_zero_shot", "T0 Zero-Shot", PALETTE["slate"]),
        ("T2_notes", "T2 Notes", PALETTE["amber"]),
        ("T3_I0", "T3 First-Order I0", PALETTE["blue"]),
        ("T3_RRSI", "T3 RRSI", PALETTE["violet"]),
        ("best_diag", "Best DiagReg Swap", PALETTE["teal"]),
        ("T4_Expert", "T4 Expert Ceiling", PALETTE["green"]),
    ]
    x = np.arange(len(primary))
    w = 0.13
    for bi, (ck, lbl, col) in enumerate(bars_spec):
        vals = []
        for b, _ in primary:
            if ck == "best_diag":
                cands = []
                for k in (
                    f"{b}__own_diag_g3", f"{b}__x_from_ds_diag_g3", f"{b}__x_from_hy4_diag_g3",
                    f"{b}__x_from_hy4flash_diag_g3",
                    "deepseek_xmodel__x_from_hy4_diag_g3" if b == "deepseek" else "",
                    "deepseek_xmodel__x_from_hy4flash_diag_g3" if b == "deepseek" else "",
                ):
                    if k and k in e2_sum:
                        cands.append(e2_sum[k]["em"] * 100.0)
                vals.append(max(cands) if cands else np.nan)
            else:
                k = f"{b}__{ck}"
                vals.append(e2_sum[k]["em"] * 100.0 if k in e2_sum else np.nan)
        offset = (bi - (len(bars_spec) - 1) / 2.0) * w
        ax1.bar(x + offset, vals, width=w, color=col, alpha=0.92, label=lbl)
    extra_anchors = [
        ("kimi_k31__T0_zero_shot", "Kimi-K3.1 T0", "#475569", ":"),
        ("glm53_flash__T0_zero_shot", "GLM-5.3 T0", "#94A3B8", "-."),
        ("qwen3_8b__T0_zero_shot", "Qwen3-8B (Open) T0", "#DC2626", "--"),
    ]
    for ek, elbl, ecol, els in extra_anchors:
        if ek in e2_sum:
            v = e2_sum[ek]["em"] * 100.0
            ax1.axhline(v, color=ecol, ls=els, lw=1.05, alpha=0.75)
            ax1.text(2.47, v + 0.35, f"{elbl}: {v:.1f}%", fontsize=6.7, color=ecol, ha="right", va="bottom")
    ax1.set_xticks(x)
    ax1.set_xticklabels([bl for _, bl in primary])
    ax1.set_ylabel("CORE-12 Sealed Exact Match (%)")
    ax1.set_ylim(48, 80)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_title("(a) Multi-Backbone Causal Ladder (CORE-12)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, ncol=2, fontsize=7.0)

    execs = [("deepseek", "DeepSeek-V4.1"), ("hy4", "HY4"), ("hy4_flash", "HY4-Flash")]
    srcs = [("ds", "DS-DiagReg"), ("hy4", "HY4-DiagReg"), ("hy4f", "HY4F-DiagReg")]
    key_map = {
        ("deepseek", "ds"): "deepseek__own_diag_g3",
        ("deepseek", "hy4"): "deepseek_xmodel__x_from_hy4_diag_g3",
        ("deepseek", "hy4f"): "deepseek_xmodel__x_from_hy4flash_diag_g3",
        ("hy4", "ds"): "hy4__x_from_ds_diag_g3",
        ("hy4", "hy4"): "hy4__own_diag_g3",
        ("hy4", "hy4f"): "hy4__x_from_hy4flash_diag_g3",
        ("hy4_flash", "ds"): "hy4_flash__x_from_ds_diag_g3",
        ("hy4_flash", "hy4"): "hy4_flash__x_from_hy4_diag_g3",
        ("hy4_flash", "hy4f"): "hy4_flash__own_diag_g3",
    }
    mat = np.full((3, 3), np.nan)
    dmat = np.full((3, 3), np.nan)
    for i, (eb, _) in enumerate(execs):
        base_i0 = e2_sum.get(f"{eb}__T3_I0", {}).get("em", np.nan) * 100.0
        for j, (sb, _) in enumerate(srcs):
            k = key_map[(eb, sb)]
            if k in e2_sum:
                v = e2_sum[k]["em"] * 100.0
                mat[i, j] = v
                if not np.isnan(base_i0):
                    dmat[i, j] = v - base_i0
    valid = mat[~np.isnan(mat)]
    vmin = float(np.min(valid) - 2.0) if len(valid) else 55.0
    vmax = float(np.max(valid) + 2.0) if len(valid) else 75.0
    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels([sl for _, sl in srcs], fontsize=8.3)
    ax2.set_yticks(np.arange(3))
    ax2.set_yticklabels([el for _, el in execs], fontsize=8.3)
    ax2.set_xlabel("Frozen Meta-Improver Source (DiagReg g=3)")
    ax2.set_ylabel("Target Cold-Start Executor")
    ax2.set_title("(b) 3x3 Cross-Backbone Meta-Transfer Matrix")
    ax2.grid(False)
    med = float(np.median(valid)) if len(valid) else 65.0
    for i in range(3):
        for j in range(3):
            if not np.isnan(mat[i, j]):
                tc = "#FFFFFF" if mat[i, j] > med + 2.5 else "#0F172A"
                d_str = f"\n({dmat[i,j]:+.1f} vs I0)" if not np.isnan(dmat[i, j]) else ""
                ax2.text(j, i, f"{mat[i,j]:.1f}%{d_str}", ha="center", va="center", color=tc, fontsize=8.3, fontweight="bold")
            else:
                ax2.text(j, i, "pending", ha="center", va="center", color="#64748B", fontsize=8.0)
    cbar = plt.colorbar(im, ax=ax2, shrink=0.88, pad=0.03)
    cbar.set_label("Sealed EM (%)", fontsize=8.2)
    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig6_cross_backbone.{ext}"), dpi=260, bbox_inches="tight")
    plt.close()
    return True


def plot_fig7_forensics_churn(e1_bin, lineages):
    comps = e1_bin.get("comparisons_vs_I0", {})
    if not comps or not lineages:
        return False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=240)

    # Panel (a): Word count bloat across generations for TextSelf vs HybridSelf vs DiagReg (mean over seeds)
    gens = [0, 1, 2, 3]
    for mode, lbl, col, mk in [
        ("text_self", "TextSelf (Unreg.)", PALETTE["coral"], "o"),
        ("hybrid_self", "HybridSelf", PALETTE["amber"], "s"),
        ("diag_reg", "DiagReg (Ours)", PALETTE["teal"], "^"),
    ]:
        lids = [f"ds_{mode}_bin_s{s}" for s in (1, 2, 3) if f"ds_{mode}_bin_s{s}" in lineages]
        if not lids:
            continue
        wc_mat = [[lineages[l]["snapshots"][g]["word_count"] for g in gens] for l in lids]
        mean_wc = np.mean(wc_mat, axis=0)
        ax1.plot(gens, mean_wc, marker=mk, color=col, lw=2.1, markersize=6.5, label=lbl)
    ax1.axhline(320, color=PALETTE["slate"], ls="--", lw=1.1, label="DiagReg Cap (320w)")
    ax1.set_xticks(gens)
    ax1.set_xticklabels([f"g={g}" for g in gens])
    ax1.set_ylabel("Evolved Meta-Improver Word Count")
    ax1.set_title("(a) Meta-Instruction Bloat Across Recursive Generations")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel (b): Item-Level Recoveries (0->1) vs Regressions (1->0) vs T3_I0 (1,000 Sealed Items)
    cand_arms = [
        ("T3_ACE", "T3 ACE"),
        ("T3_ETGPO", "T3 ETGPO"),
        ("T3_RRSI", "T3 RRSI"),
        ("T4_text_self_g3_s1", "T4 TextSelf"),
        ("T4_hybrid_self_g3_s1", "T4 Hybrid"),
        ("T4_diag_reg_g3_s1", "T4 DiagReg"),
        ("T4_Expert", "T4 Expert"),
    ]
    present = [(a, lbl) for a, lbl in cand_arms if a in comps]
    if present:
        x = np.arange(len(present))
        recs = [comps[a]["recoveries"] for a, _ in present]
        regs = [-comps[a]["regressions"] for a, _ in present]
        nets = [comps[a]["recoveries"] - comps[a]["regressions"] for a, _ in present]
        ax2.bar(x, recs, width=0.52, color=PALETTE["teal"], alpha=0.88, label=r"Recoveries ($0 \to 1$)")
        ax2.bar(x, regs, width=0.52, color=PALETTE["coral"], alpha=0.82, label=r"Regressions ($1 \to 0$)")
        ax2.plot(x, nets, color=PALETTE["navy"], marker="o", lw=1.8, markersize=5.5, label="Net Item Gain")
        ax2.axhline(0, color="#0F172A", lw=0.9)
        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for _, lbl in present], fontsize=7.8, rotation=12)
        ax2.set_ylabel("Item Count (out of 1,000 Sealed Items)")
        ax2.set_title("(b) Asymmetric Item Recoveries vs. Regressions (Relative to I0)")
        ax2.set_ylim(-145, 195)
        ax2.legend(loc="upper center", frameon=True, framealpha=0.93, ncol=3, fontsize=7.3, columnspacing=0.8)

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig7_forensics_churn.{ext}"), dpi=260, bbox_inches="tight")
    plt.close()
    return True


def main():
    manifest = load_json_opt(os.path.join(DATA_DIR, "MANIFEST.json"))
    e1_bin = analyze_e1(manifest, "oracle_binary")
    e1_rich = analyze_e1(manifest, "oracle_rich")
    lineages = analyze_meta_lineages()
    e2_sum, _ = analyze_e2_e3()
    e4 = analyze_e4_trackb()
    e5 = analyze_e5_div()
    e6 = analyze_e6_pareto()

    summary = {
        "e1_binary": e1_bin,
        "e1_rich": e1_rich,
        "meta_lineages": lineages,
        "rsi_tax_breakeven": compute_rsi_tax_breakeven(e1_bin, lineages),
        "e2_e3_core12": e2_sum,
        "e4_trackb_core8": e4,
        "e5_diversity_core12": e5,
        "e6_pareto_core8": e6,
    }
    out_path = os.path.join(RES_DIR, "analysis_summary.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {out_path}")

    made = {
        "fig3": plot_fig3_multigen_and_ladder(e1_bin, lineages),
        "fig4": plot_fig4_trackb_goodhart(e4),
        "fig5": plot_fig5_pareto_diversity(e6, e5, e1_bin),
        "fig6": plot_fig6_cross_backbone(e2_sum),
        "fig7": plot_fig7_forensics_churn(e1_bin, lineages),
    }
    print("Figures generated:", made)


if __name__ == "__main__":
    main()
