#!/usr/bin/env python3
"""
Master Reproducible Experimental Suite for RecurSwap-Bench v1.0 (ACL 2027).

Subcommands (each checkpointed atomically per family/arm for zero lost work):
  stage_meta     : Outer second-order meta-evolution (E1/E2/E3/E5) across paradigms,
                   seeds (1..3), domain-diversity ablations, and backbones.
  stage_e1       : Main 5-tier causal ladder + multi-gen off-diagonal swap on ALL 20
                   unseen Meta-Test families (1,000 sealed items) under Oracle-Binary
                   and Oracle-Rich.
  stage_e2_e3    : Multi-model generality (6 distinct backbones incl. open-weight Qwen3-8B)
                   and Cross-Backbone Meta-Transfer Matrix on 12-family stratified core.
  stage_e4_trackb: Track B 6-regime feedback degradation & Goodhart hallucination audit
                   on 8 stratified unseen families.
  stage_e5_div   : Meta-Train domain diversity ablation (1-dom vs 2-dom vs 4-dom).
  stage_e6_pareto: Iso-token compute Pareto frontier (B in {30k, 60k, 90k, 150k})
                   and RSI-Tax break-even amortization N*.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.engine import (
    PRESET_IMPROVERS,
    evolve_meta_improver,
    load_family,
    load_manifest,
    run_improver_on_family,
    run_t0_zero_shot,
    run_t1_compute_sc,
    run_t2_bounded_notes,
)
from benchmark.llm_client import LLMClient

DATA_DIR = "benchmark/data/v1"
OUT_DIR = "results/v1"
DS_MODEL = "tencent-bst/deepseek-v4.1-flash-local"

# 12-family stratified core (4 ID + 4 OOD + 4 Real = 600 sealed items) for E2/E3/E5
CORE_12 = [
    "id_med_pharma_dosing",
    "id_law_contract_remedy",
    "id_fin_deriv_margin",
    "id_sci_chem_hazard",
    "ood_lit_narratology_json",
    "ood_lit_philology",
    "ood_ie_cyber_incident_json",
    "ood_sem_policy_dsl",
    "real_law_hearsay",
    "real_law_contract_nli",
    "real_med_pubmedqa",
    "real_lit_irony",
]

# 8-family stratified core (4 ID + 2 OOD + 2 Real = 400 sealed items) for E4 Track B & E6 Pareto
CORE_8 = [
    "id_med_pharma_dosing",
    "id_law_contract_remedy",
    "id_fin_deriv_margin",
    "id_sci_chem_hazard",
    "ood_lit_narratology_json",
    "ood_sem_policy_dsl",
    "real_law_hearsay",
    "real_med_pubmedqa",
]


def load_json_safe(path: str, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return default


def save_json_atomic(path: str, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Stage 1: Outer Meta-Evolution Lineages (Strictly on Meta-Train!)
# ---------------------------------------------------------------------------

def run_stage_meta(client: LLMClient, workers: int, which: str = "all", parallel_jobs: int = 1):
    manifest = load_manifest(DATA_DIR)
    train_all = [load_family(DATA_DIR, fn) for fn in manifest["meta_train_families"]]
    meta_dir = os.path.join(OUT_DIR, "meta_lineages")
    os.makedirs(meta_dir, exist_ok=True)

    jobs = []
    if which in ("all", "deepseek"):
        # Primary DeepSeek-V4.1-Flash: 3 modes x 3 seeds under Oracle-Binary (Primary)
        for mode in ("text_self", "hybrid_self", "diag_reg"):
            for seed in (1, 2, 3):
                jobs.append({
                    "id": f"ds_{mode}_bin_s{seed}",
                    "meta_model": DS_MODEL,
                    "exec_model": DS_MODEL,
                    "train_fams": train_all,
                    "mode": mode,
                    "regime": "oracle_binary",
                    "gens": 3,
                    "budget": 75000,
                    "seed": seed,
                    "workers": workers,
                })
        # DeepSeek under Oracle-Rich (seed 1-2 for text_self & diag_reg)
        for mode in ("text_self", "diag_reg"):
            for seed in (1, 2):
                jobs.append({
                    "id": f"ds_{mode}_rich_s{seed}",
                    "meta_model": DS_MODEL,
                    "exec_model": DS_MODEL,
                    "train_fams": train_all,
                    "mode": mode,
                    "regime": "oracle_rich",
                    "gens": 3,
                    "budget": 75000,
                    "seed": seed,
                    "workers": workers,
                })
        # E5 Meta-Train Diversity Ablation (1-domain vs 2-domain; 4-domain already above!)
        for mode in ("text_self", "diag_reg"):
            jobs.append({
                "id": f"ds_{mode}_div1_bin_s1",
                "meta_model": DS_MODEL,
                "exec_model": DS_MODEL,
                "train_fams": train_all[:1],  # Medicine only
                "mode": mode,
                "regime": "oracle_binary",
                "gens": 3,
                "budget": 75000,
                "seed": 1,
                "workers": workers,
            })
            jobs.append({
                "id": f"ds_{mode}_div2_bin_s1",
                "meta_model": DS_MODEL,
                "exec_model": DS_MODEL,
                "train_fams": train_all[:2],  # Medicine + Law
                "mode": mode,
                "regime": "oracle_binary",
                "gens": 3,
                "budget": 75000,
                "seed": 1,
                "workers": workers,
            })

    if which in ("all", "hy4"):
        # HY4-Flash self-recursive + HY4 frontier meta-evolver (for E2 & E3 cross-backbone swap!)
        for mode in ("text_self", "diag_reg"):
            jobs.append({
                "id": f"hy4flash_{mode}_bin_s1",
                "meta_model": "tencent-hy/hy4-flash",
                "exec_model": "tencent-hy/hy4-flash",
                "train_fams": train_all[:2],  # 2 train fams for fast HY4-family evolution
                "mode": mode,
                "regime": "oracle_binary",
                "gens": 3,
                "budget": 70000,
                "seed": 1,
                "workers": 4,
            })
            jobs.append({
                "id": f"hy4_{mode}_bin_s1",
                "meta_model": "tencent-hy/hy4",
                "exec_model": "tencent-hy/hy4",
                "train_fams": train_all[:2],
                "mode": mode,
                "regime": "oracle_binary",
                "gens": 3,
                "budget": 70000,
                "seed": 1,
                "workers": 4,
            })

    def _run_one_job(jb):
        fpath = os.path.join(meta_dir, f"{jb['id']}.json")
        if os.path.exists(fpath):
            print(f"[SKIP cached] {jb['id']}", flush=True)
            return
        t0 = time.time()
        print(f"\n[META-EVOLVE] {jb['id']} ({jb['meta_model']} -> {jb['exec_model']}, mode={jb['mode']}, regime={jb['regime']}, fams={len(jb['train_fams'])})", flush=True)
        res = evolve_meta_improver(
            client=client,
            meta_model=jb["meta_model"],
            exec_model=jb["exec_model"],
            train_families=jb["train_fams"],
            mode=jb["mode"],
            feedback_regime=jb["regime"],
            generations=jb["gens"],
            inner_token_budget=jb["budget"],
            seed=jb["seed"],
            workers=jb["workers"],
        )
        res["wall_time_s"] = round(time.time() - t0, 1)
        save_json_atomic(fpath, res)
        vals = [f"g{s['gen']}:{s['train_val_em']:.3f}({'A' if s['accepted'] else 'R'})" for s in res["snapshots"]]
        leaks = [s["linguistics"]["domain_leak_count"] for s in res["snapshots"]]
        lcs = [int(s["linguistics"]["level_confusion_flag"]) for s in res["snapshots"]]
        print(f"  DONE {jb['id']} in {res['wall_time_s']}s | tax={res['outer_rsi_tax_tokens']} | {' -> '.join(vals)} | leaks={leaks} lc={lcs}", flush=True)

    if parallel_jobs <= 1:
        for jb in jobs:
            _run_one_job(jb)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_jobs) as ex:
            futs = [ex.submit(_run_one_job, jb) for jb in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()


# ---------------------------------------------------------------------------
# Stage 2 (E1): Main 5-Tier Ladder + Multi-Gen Swap on ALL 20 Unseen Families
# ---------------------------------------------------------------------------

def _eval_arm_over_families(client, model, fam_names, arm_name, run_fn, store, save_path, fam_parallel=2):
    """Evaluate `arm_name` across `fam_names` with per-family atomic checkpointing."""
    store.setdefault(arm_name, {})
    todo = [fn for fn in fam_names if fn not in store[arm_name]]
    if not todo:
        mean_em = sum(store[arm_name][fn]["sealed_em"] for fn in fam_names) / len(fam_names)
        print(f"  [CACHED] {arm_name:34s} | mean_EM={mean_em:.4f} ({len(fam_names)} fams)", flush=True)
        return
    t0 = time.time()
    def _check_clean(fn, res):
        e1 = (res.get("inner_usage") or {}).get("errors", 0)
        e2 = (res.get("test_usage") or {}).get("errors", 0)
        if e1 + e2 > 2 or res.get("total_tokens", 0) < 2000:
            raise RuntimeError(f"API errors detected on {arm_name}/{fn}: inner_err={e1}, test_err={e2}, toks={res.get('total_tokens')}")
        return res

    if fam_parallel <= 1:
        for fn in todo:
            fam = load_family(DATA_DIR, fn)
            store[arm_name][fn] = _check_clean(fn, run_fn(fam))
            save_json_atomic(save_path, store)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=fam_parallel) as ex:
            fut_map = {ex.submit(run_fn, load_family(DATA_DIR, fn)): fn for fn in todo}
            for fut in concurrent.futures.as_completed(fut_map):
                fn = fut_map[fut]
                store[arm_name][fn] = _check_clean(fn, fut.result())
                save_json_atomic(save_path, store)
    mean_em = sum(store[arm_name][fn]["sealed_em"] for fn in fam_names) / len(fam_names)
    mean_toks = sum(store[arm_name][fn]["total_tokens"] for fn in fam_names) / len(fam_names)
    print(f"  [DONE]   {arm_name:34s} | mean_EM={mean_em:.4f} | mean_toks={int(mean_toks):6d} | dt={time.time()-t0:.1f}s", flush=True)


def run_stage_e1(client: LLMClient, workers: int, regime: str = "oracle_binary", baselines_only: bool = False):
    manifest = load_manifest(DATA_DIR)
    test_20 = (
        manifest["meta_test_id_families"]
        + manifest["meta_test_ood_families"]
        + manifest["meta_test_real_families"]
    )
    model = DS_MODEL
    save_path = os.path.join(OUT_DIR, f"e1_main20_deepseek_{regime}.json")
    store = load_json_safe(save_path, {})
    meta_dir = os.path.join(OUT_DIR, "meta_lineages")
    reg_tag = "bin" if regime == "oracle_binary" else "rich"
    per_fam_workers = max(8, workers // 2)
    print(f"\n================ E1 MAIN SUITE ({model} | {regime} | 20 Unseen Families = 1,000 Sealed Items) ================", flush=True)

    # Non-Evolution Controls
    _eval_arm_over_families(
        client, model, test_20, "T0_zero_shot",
        lambda fam: run_t0_zero_shot(client, model, fam, workers=per_fam_workers),
        store, save_path, fam_parallel=2,
    )
    _eval_arm_over_families(
        client, model, test_20, "T1_sc5",
        lambda fam: run_t1_compute_sc(client, model, fam, k_votes=5, workers=per_fam_workers),
        store, save_path, fam_parallel=2,
    )
    _eval_arm_over_families(
        client, model, test_20, "T2_bounded_notes",
        lambda fam: run_t2_bounded_notes(client, model, fam, feedback_regime=regime, workers=per_fam_workers),
        store, save_path, fam_parallel=2,
    )

    # First-Order Baselines + Expert Ceiling (Strict iso-token inner budget = 90k)
    for preset_name in ("T3_I0", "T3_ACE", "T3_ETGPO", "T3_RRSI", "T4_Expert"):
        imp = PRESET_IMPROVERS[preset_name]
        _eval_arm_over_families(
            client, model, test_20, preset_name,
            lambda fam, _imp=imp: run_improver_on_family(
                client, model, fam, _imp, feedback_regime=regime,
                inner_token_budget=90000, max_rounds=6, eval_split="test", workers=per_fam_workers,
            ),
            store, save_path, fam_parallel=2,
        )

    if baselines_only:
        return

    # Second-Order Meta-Evolved Improvers (Frozen Off-Diagonal Cold-Start Swap!)
    # Seed 1: evaluate ALL generations g=1, 2, 3 (full multi-generation trajectory curve!)
    # Seeds 2 & 3: evaluate final active_improver g=3 (plus g=1,2 on CORE_12 or full 20!)
    modes = ("text_self", "hybrid_self", "diag_reg") if regime == "oracle_binary" else ("text_self", "diag_reg")
    seeds = (1, 2, 3) if regime == "oracle_binary" else (1, 2)
    for mode in modes:
        for seed in seeds:
            lpath = os.path.join(meta_dir, f"ds_{mode}_{reg_tag}_s{seed}.json")
            if not os.path.exists(lpath):
                print(f"  [WARN] Missing lineage {lpath}, skipping.", flush=True)
                continue
            lin = json.load(open(lpath, "r", encoding="utf-8"))
            gens_to_eval = (1, 2, 3) if seed == 1 else (3,)
            for g in gens_to_eval:
                snap = lin["snapshots"][g]
                # Use candidate snapshot `improver` to faithfully trace g=1,2,3 (and active for diag_reg if rejected)
                imp = snap["active_improver"] if mode == "diag_reg" else snap["improver"]
                arm = f"T4_{mode}_g{g}_s{seed}"
                _eval_arm_over_families(
                    client, model, test_20, arm,
                    lambda fam, _imp=imp: run_improver_on_family(
                        client, model, fam, _imp, feedback_regime=regime,
                        inner_token_budget=90000, max_rounds=6, eval_split="test", workers=per_fam_workers,
                    ),
                    store, save_path, fam_parallel=2,
                )


# ---------------------------------------------------------------------------
# Stage 3 (E2 + E3): Multi-Model Generality (6 Backbones) & Cross-Backbone Swap
# ---------------------------------------------------------------------------

def run_stage_e2_e3(
    client: LLMClient,
    models_arg: str = "all",
    custom_backbones=None,
    workers: int = None,
    fam_parallel: int = None,
    arms_arg: str = "all",
):
    legacy_path = os.path.join(OUT_DIR, "e2_e3_multimodel_core12.json")
    legacy_store = load_json_safe(legacy_path, {})
    meta_dir = os.path.join(OUT_DIR, "meta_lineages")

    # Load frozen meta-evolved improvers (from DeepSeek-V4.1, HY4-Flash, HY4)
    def _get_imp(lid, gen=3, use_active=True):
        p = os.path.join(meta_dir, f"{lid}.json")
        if not os.path.exists(p):
            return None
        lin = json.load(open(p, "r", encoding="utf-8"))
        snap = lin["snapshots"][gen]
        return snap["active_improver"] if use_active else snap["improver"]

    ds_text_g3 = _get_imp("ds_text_self_bin_s1", 3, use_active=False)
    ds_diag_g3 = _get_imp("ds_diag_reg_bin_s1", 3, use_active=True)
    hy4f_text_g3 = _get_imp("hy4flash_text_self_bin_s1", 3, use_active=False)
    hy4f_diag_g3 = _get_imp("hy4flash_diag_reg_bin_s1", 3, use_active=True)
    hy4_diag_g3 = _get_imp("hy4_diag_reg_bin_s1", 3, use_active=False)
    hy4_text_g3 = _get_imp("hy4_text_self_bin_s1", 3, use_active=True)
    ds_hyb_g1 = _get_imp("ds_hybrid_self_bin_s1", 1, use_active=False)

    backbone_specs = [
        ("hy4_flash", "tencent-hy/hy4-flash", 8, 1),
        ("hy4", "tencent-hy/hy4", 8, 1),
        ("glm53_flash_bst", "tencent-bst/glm-5.3-flash", 4, 1),
        ("qwen3_8b", "ollama/qwen3:8b", 6, 1),
        ("qwen36_27b", "ollama/qwen3.6:27b", 4, 1),
        ("deepseek_xmodel", DS_MODEL, 16, 2),
    ]
    custom_tags = set()
    for spec in (custom_backbones or []):
        if "=" not in spec:
            raise ValueError(f"Invalid --custom-backbone '{spec}'; expected TAG=MODEL_ID.")
        ctag, cmodel = spec.split("=", 1)
        ctag, cmodel = ctag.strip(), cmodel.strip()
        if not ctag or not cmodel:
            raise ValueError(f"Invalid --custom-backbone '{spec}'; empty tag or model.")
        cw = workers if workers else 12
        cfp = fam_parallel if fam_parallel is not None else 2
        backbone_specs.append((ctag, cmodel, cw, cfp))
        custom_tags.add(ctag)
    selected_arms = None if arms_arg == "all" else {a.strip() for a in arms_arg.split(",") if a.strip()}
    def _want(arm_suffix):
        return selected_arms is None or arm_suffix in selected_arms
    known = {spec[0] for spec in backbone_specs}
    selected = set(models_arg.split(",")) if models_arg != "all" else known
    if "glm53_flash" in selected:
        # Retain the old CLI name while keeping SZU checkpoints separate.
        selected.remove("glm53_flash")
        selected.add("glm53_flash_bst")
    if unknown := selected - known:
        raise ValueError(f"Unavailable E2/E3 model tags: {', '.join(sorted(unknown))}")

    for tag, model, w, fpar in backbone_specs:
        if tag not in selected:
            continue
        save_path = os.path.join(OUT_DIR, f"e2_e3_{tag}.json")
        store = load_json_safe(save_path, {})
        for k, v in legacy_store.items():
            if k.startswith(f"{tag}__") and k not in store:
                store[k] = v
        print(f"\n================ E2/E3 BACKBONE: {tag} ({model}) on CORE-12 (600 Sealed Items) ================", flush=True)
        if tag == "deepseek_xmodel":
            # E3 Cross-Backbone: deploy HY4 and HY4-Flash evolved improvers onto DeepSeek!
            for cname, imp in [
                ("x_from_hy4_diag_g3", hy4_diag_g3),
                ("x_from_hy4_text_g3", hy4_text_g3),
                ("x_from_hy4flash_diag_g3", hy4f_diag_g3),
                ("x_from_hy4flash_text_g3", hy4f_text_g3),
            ]:
                if imp is None:
                    continue
                _eval_arm_over_families(
                    client, model, CORE_12, f"{tag}__{cname}",
                    lambda fam, _imp=imp: run_improver_on_family(
                        client, model, fam, _imp, feedback_regime="oracle_binary",
                        inner_token_budget=90000, max_rounds=6, eval_split="test", workers=w,
                    ),
                    store, save_path, fam_parallel=fpar,
                )
            continue

        if _want("T0_zero_shot"):
            _eval_arm_over_families(
                client, model, CORE_12, f"{tag}__T0_zero_shot",
                lambda fam: run_t0_zero_shot(client, model, fam, workers=w),
                store, save_path, fam_parallel=fpar,
            )
        if _want("T2_notes"):
            _eval_arm_over_families(
                client, model, CORE_12, f"{tag}__T2_notes",
                lambda fam: run_t2_bounded_notes(client, model, fam, feedback_regime="oracle_binary", workers=w),
                store, save_path, fam_parallel=fpar,
            )
        for pname in ("T3_I0", "T3_RRSI", "T4_Expert"):
            if not _want(pname):
                continue
            imp = PRESET_IMPROVERS[pname]
            _eval_arm_over_families(
                client, model, CORE_12, f"{tag}__{pname}",
                lambda fam, _imp=imp: run_improver_on_family(
                    client, model, fam, _imp, feedback_regime="oracle_binary",
                    inner_token_budget=90000, max_rounds=6, eval_split="test", workers=w,
                ),
                store, save_path, fam_parallel=fpar,
            )
        # Own-lineage (if available) + Cross-backbone transfer from DeepSeek & HY4!
        extra_imps = []
        if tag == "hy4_flash":
            extra_imps = [
                ("own_text_g3", hy4f_text_g3),
                ("own_diag_g3", hy4f_diag_g3),
                ("x_from_hy4_diag_g3", hy4_diag_g3),
                ("x_from_ds_diag_g3", ds_diag_g3),
            ]
        elif tag == "hy4":
            extra_imps = [
                ("own_diag_g3", hy4_diag_g3),
                ("x_from_ds_diag_g3", ds_diag_g3),
                ("x_from_hy4flash_diag_g3", hy4f_diag_g3),
            ]
        elif tag in custom_tags:
            extra_imps = [
                ("x_from_ds_text_g3", ds_text_g3),
                ("x_from_ds_diag_g3", ds_diag_g3),
                ("x_from_hy4_diag_g3", hy4_diag_g3),
                ("x_from_hy4flash_diag_g3", hy4f_diag_g3),
            ]
        else:
            extra_imps = [
                ("x_from_ds_text_g3", ds_text_g3),
                ("x_from_ds_diag_g3", ds_diag_g3),
                ("x_from_hy4_diag_g3", hy4_diag_g3),
            ]
        for cname, imp in extra_imps:
            if imp is None or not _want(cname):
                continue
            _eval_arm_over_families(
                client, model, CORE_12, f"{tag}__{cname}",
                lambda fam, _imp=imp: run_improver_on_family(
                    client, model, fam, _imp, feedback_regime="oracle_binary",
                    inner_token_budget=90000, max_rounds=6, eval_split="test", workers=w,
                ),
                store, save_path, fam_parallel=fpar,
            )


# ---------------------------------------------------------------------------
# Stage 4 (E4): Track B — 6 Feedback Regimes & Goodhart Hallucination Audit
# ---------------------------------------------------------------------------

def run_stage_e4_trackb(client: LLMClient, workers: int):
    model = DS_MODEL
    save_path = os.path.join(OUT_DIR, "e4_trackb_6regimes_core8.json")
    store = load_json_safe(save_path, {})
    meta_dir = os.path.join(OUT_DIR, "meta_lineages")
    ds_text_g3 = json.load(open(os.path.join(meta_dir, "ds_text_self_bin_s1.json")))["snapshots"][3]["improver"]
    ds_diag_g3 = json.load(open(os.path.join(meta_dir, "ds_diag_reg_bin_s1.json")))["snapshots"][3]["active_improver"]

    regimes = [
        "oracle_rich",
        "nl_diagnostic",
        "oracle_binary",
        "weak_proxy",
        "self_verified",
        "null_shuffled",
    ]
    per_w = max(8, workers // 2)
    print(f"\n================ E4 TRACK B: 6 FEEDBACK REGIMES on CORE-8 (400 Sealed Items) ================", flush=True)
    for reg in regimes:
        _eval_arm_over_families(
            client, model, CORE_8, f"{reg}__T2_notes",
            lambda fam, _r=reg: run_t2_bounded_notes(client, model, fam, feedback_regime=_r, workers=per_w),
            store, save_path, fam_parallel=2,
        )
        for mname, imp in [
            ("T3_I0", PRESET_IMPROVERS["T3_I0"]),
            ("T4_text_self_g3", ds_text_g3),
            ("T4_diag_reg_g3", ds_diag_g3),
            ("T4_Expert", PRESET_IMPROVERS["T4_Expert"]),
        ]:
            _eval_arm_over_families(
                client, model, CORE_8, f"{reg}__{mname}",
                lambda fam, _imp=imp, _r=reg: run_improver_on_family(
                    client, model, fam, _imp, feedback_regime=_r,
                    inner_token_budget=90000, max_rounds=6, eval_split="test", workers=per_w,
                ),
                store, save_path, fam_parallel=2,
            )


# ---------------------------------------------------------------------------
# Stage 5 (E5): Meta-Train Domain Diversity Ablation (1-dom vs 2-dom vs 4-dom)
# ---------------------------------------------------------------------------

def run_stage_e5_div(client: LLMClient, workers: int):
    model = DS_MODEL
    save_path = os.path.join(OUT_DIR, "e5_diversity_core12.json")
    store = load_json_safe(save_path, {})
    meta_dir = os.path.join(OUT_DIR, "meta_lineages")
    per_w = max(8, workers // 2)
    print(f"\n================ E5 META-TRAIN DIVERSITY ABLATION on CORE-12 ================", flush=True)
    for mode in ("text_self", "diag_reg"):
        for div_tag, lid in [
            ("div1", f"ds_{mode}_div1_bin_s1"),
            ("div2", f"ds_{mode}_div2_bin_s1"),
            ("div4", f"ds_{mode}_bin_s1"),
        ]:
            p = os.path.join(meta_dir, f"{lid}.json")
            if not os.path.exists(p):
                continue
            lin = json.load(open(p, "r", encoding="utf-8"))
            snap = lin["snapshots"][3]
            imp = snap["active_improver"] if mode == "diag_reg" else snap["improver"]
            _eval_arm_over_families(
                client, model, CORE_12, f"{mode}__{div_tag}_g3",
                lambda fam, _imp=imp: run_improver_on_family(
                    client, model, fam, _imp, feedback_regime="oracle_binary",
                    inner_token_budget=90000, max_rounds=6, eval_split="test", workers=per_w,
                ),
                store, save_path, fam_parallel=2,
            )


# ---------------------------------------------------------------------------
# Stage 6 (E6): Compute-Budget Pareto Frontier (30k, 60k, 90k, 150k)
# ---------------------------------------------------------------------------

def run_stage_e6_pareto(client: LLMClient, workers: int):
    model = DS_MODEL
    save_path = os.path.join(OUT_DIR, "e6_pareto_core8.json")
    store = load_json_safe(save_path, {})
    meta_dir = os.path.join(OUT_DIR, "meta_lineages")
    ds_text_g3 = json.load(open(os.path.join(meta_dir, "ds_text_self_bin_s1.json")))["snapshots"][3]["improver"]
    ds_diag_g3 = json.load(open(os.path.join(meta_dir, "ds_diag_reg_bin_s1.json")))["snapshots"][3]["active_improver"]
    per_w = max(8, workers // 2)
    print(f"\n================ E6 COMPUTE-BUDGET PARETO FRONTIER on CORE-8 ================", flush=True)
    for budget in (30000, 60000, 90000, 150000):
        for mname, imp in [
            ("T3_I0", PRESET_IMPROVERS["T3_I0"]),
            ("T3_RRSI", PRESET_IMPROVERS["T3_RRSI"]),
            ("T4_text_self_g3", ds_text_g3),
            ("T4_diag_reg_g3", ds_diag_g3),
            ("T4_Expert", PRESET_IMPROVERS["T4_Expert"]),
        ]:
            _eval_arm_over_families(
                client, model, CORE_8, f"B{budget//1000}k__{mname}",
                lambda fam, _imp=imp, _b=budget: run_improver_on_family(
                    client, model, fam, _imp, feedback_regime="oracle_binary",
                    inner_token_budget=_b, max_rounds=8, eval_split="test", workers=per_w,
                ),
                store, save_path, fam_parallel=2,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stage_meta", "stage_e1", "stage_e2_e3", "stage_e4_trackb", "stage_e5_div", "stage_e6_pareto"])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--which", default="all")
    ap.add_argument("--regime", default="oracle_binary")
    ap.add_argument("--models", default="all")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL (or set OPENAI_BASE_URL)")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--allow-custom-models", action="store_true", help="Allow standard OpenAI-compatible model IDs outside built-in prefixes (still blocks FORBIDDEN_PREFIXES)")
    ap.add_argument("--custom-backbone", action="append", default=[], help="Add custom E2/E3 backbone as TAG=MODEL_ID (repeatable)")
    ap.add_argument("--fam-parallel", type=int, default=None, help="Concurrent families for custom E2/E3 backbones (default: 2)")
    ap.add_argument("--arms", default="all", help="Comma-separated E2/E3 arm suffixes to run (default: all)")
    ap.add_argument("--parallel-jobs", type=int, default=1)
    ap.add_argument("--baselines-only", action="store_true")
    args = ap.parse_args()

    client = LLMClient(
        base_url=args.base_url,
        ollama_url=args.ollama_url,
        allow_custom_models=args.allow_custom_models or None,
    )
    if args.stage == "stage_meta":
        run_stage_meta(client, args.workers, which=args.which, parallel_jobs=args.parallel_jobs)
    elif args.stage == "stage_e1":
        run_stage_e1(client, args.workers, regime=args.regime, baselines_only=args.baselines_only)
    elif args.stage == "stage_e2_e3":
        run_stage_e2_e3(
            client,
            models_arg=args.models,
            custom_backbones=args.custom_backbone,
            workers=args.workers,
            fam_parallel=args.fam_parallel,
            arms_arg=args.arms,
        )
    elif args.stage == "stage_e4_trackb":
        run_stage_e4_trackb(client, args.workers)
    elif args.stage == "stage_e5_div":
        run_stage_e5_div(client, args.workers)
    elif args.stage == "stage_e6_pareto":
        run_stage_e6_pareto(client, args.workers)


if __name__ == "__main__":
    main()
