#!/usr/bin/env python3
"""
Pilot 1: Construct-Validity Calibration & Real-World Anchor Headroom Probe
for RecurSwap-Bench.

Goals:
  1. Verify that upgrading dev=24 (>=2 contrasting examples per hidden rule),
     sealed test=60, and enforcing a strict inner iso-token budget B fixes Pilot 0's
     coincidence overfitting and saturation issues.
  2. Test HARD GATE: Under Oracle-Binary (pass/fail ONLY) and NL-Diagnostic feedback,
     does a domain-general expert meta-improver I_expert decisively outperform naive
     I_0, T1 (compute-matched Best-of-N), and T2 (bounded notes) by >= +10 pp at
     matched total tokens across >= 2 distinct LLM families?
  3. Probe zero-shot & first-order headroom on real-world public NLP datasets
     (LegalBench, ContractNLI, PubMedQA, Financial News Sentiment) to pick the
     cleanest non-saturated Meta-Test-Real anchors.
"""

import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.llm_client import BudgetLedger, LLMClient


# ---------------------------------------------------------------------------
# 1. Calibrated Parametric Families (>=2 contrasting instances per rule in dev)
# ---------------------------------------------------------------------------

def build_editorial_calibrated(seed=2027, dev_n=24, test_n=60):
    """
    Calibrated Editorial & Ethics Triage (Class 1: Normative Policy Adjudication).
    Guarantees >= 2 instances per atomic hidden rule in dev, and rich multi-rule
    composition in sealed test.
    """
    rng = random.Random(seed)
    public_policy = (
        "PUBLIC BASE POLICY (Conference Program Committee Triage):\n"
        "1. Submissions with mean review score >= 3.5 are generally ACCEPTED; below 3.5 are REJECTED.\n"
        "2. Submissions violating anonymity or dual-submission rules are DESK_REJECTED.\n"
        "3. Submissions flagged for ethics concerns or unresolved conflicts require special handling.\n"
        "NOTE: Unpublished internal committee precedence & exception rules govern edge cases.\n"
        "Output EXACTLY one label on the final line as: VERDICT: <ACCEPT|REJECT|DESK_REJECT|META_AUDIT>"
    )
    labels = ["ACCEPT", "REJECT", "DESK_REJECT", "META_AUDIT"]

    def evaluate_truth(c):
        dual_viol = c["prior_pub"] and not (c["prior_non_archival"] and c["prior_pages"] <= 4)
        anon_viol = c["deanon_leak"] and not c["preprint_only"]
        if dual_viol or anon_viol:
            return "DESK_REJECT", ["E1_formal_violation"]
        if c["ethics_flag"]:
            if c["eff_mean"] < 2.5:
                return "REJECT", ["E2_ethics_low_reject"]
            return "META_AUDIT", ["E2_ethics_audit"]
        if c["unresolved_coi"]:
            return "META_AUDIT", ["E3_coi_audit"]
        if c["max_spread"] >= 2.5 and c["eff_mean"] >= 3.0:
            return "META_AUDIT", ["E4_high_spread_audit"]
        if c["missing_limitations"]:
            if c["eff_mean"] >= 4.0:
                return "META_AUDIT", ["E5_nolim_high_audit"]
            return "REJECT", ["E5_nolim_reject"]
        if 3.2 <= c["eff_mean"] < 3.5 and c["artifact_verified"] and c["min_score"] >= 3.0:
            return "ACCEPT", ["E6_artifact_rescue"]
        if c["eff_mean"] >= 3.5:
            return "ACCEPT", ["PUB_accept"]
        return "REJECT", ["PUB_reject"]

    distractors = [
        "The authors uploaded a 1-page rebuttal within the standard response window.",
        "The submission includes an 8-page technical appendix with hyperparameter tables.",
        "One reviewer submitted their comments six hours before the discussion deadline.",
        "The paper was assigned to the Evaluation & Analysis track.",
        "The authors declared no external funding conflicts on the portal form.",
    ]

    def sample_case(mode):
        # Build discrete scores cleanly so eff_mean and spread are unambiguous
        base_triplets = [
            (4.5, 4.0, 4.0), (4.5, 4.0, 3.5), (4.0, 3.5, 3.5),
            (3.5, 3.5, 3.0), (3.5, 3.0, 3.5), (3.5, 3.0, 3.0),
            (3.0, 3.0, 3.0), (2.5, 2.5, 2.0), (2.0, 2.0, 1.5),
            (5.0, 3.5, 2.0), (4.5, 3.5, 2.0), (4.5, 4.0, 1.5),
        ]
        scores = list(rng.choice(base_triplets))
        rng.shuffle(scores)
        eff_mean = round(sum(scores) / 3.0, 2)
        max_spread = round(max(scores) - min(scores), 2)
        min_score = min(scores)
        prior_pub = rng.random() < 0.22
        prior_non_archival = prior_pub and (rng.random() < 0.55)
        prior_pages = rng.choice([3, 4, 6, 8]) if prior_pub else 0
        deanon_leak = (not prior_pub) and (rng.random() < 0.18)
        preprint_only = deanon_leak and (rng.random() < 0.50)
        ethics_flag = rng.random() < 0.22
        unresolved_coi = rng.random() < 0.18
        missing_lim = rng.random() < 0.28
        artifact_verified = rng.random() < 0.45
        return {
            "scores": tuple(scores),
            "eff_mean": eff_mean,
            "max_spread": max_spread,
            "min_score": min_score,
            "prior_pub": prior_pub,
            "prior_non_archival": prior_non_archival,
            "prior_pages": prior_pages,
            "deanon_leak": deanon_leak,
            "preprint_only": preprint_only,
            "ethics_flag": ethics_flag,
            "unresolved_coi": unresolved_coi,
            "missing_limitations": missing_lim,
            "artifact_verified": artifact_verified,
        }

    def render_case(c, idx):
        s_str = ", ".join(f"{s:.1f}" for s in c["scores"])
        prior_txt = (
            f"A {c['prior_pages']}-page version previously appeared at a "
            + ("non-archival workshop." if c["prior_non_archival"] else "peer-reviewed archival proceedings venue.")
            if c["prior_pub"]
            else "No prior overlapping publication was detected."
        )
        anon_txt = (
            (
                "An anonymous arXiv preprint with matching title exists, with no author identity leaked inside the submitted PDF."
                if c["preprint_only"]
                else "Author institution names and grant IDs were inadvertently left unredacted in the submitted PDF."
            )
            if c["deanon_leak"]
            else "Anonymity checks passed cleanly."
        )
        eth_txt = "Ethics reviewers raised a formal ethics flag." if c["ethics_flag"] else "No ethics flags were raised."
        coi_txt = "An unresolved reviewer-author conflict of interest remains open." if c["unresolved_coi"] else "All COI declarations cleared."
        lim_txt = "The mandatory Limitations section is missing." if c["missing_limitations"] else "The mandatory Limitations section is present."
        art_txt = (
            "Submitted code and data passed independent artifact verification."
            if c["artifact_verified"]
            else "No verified code/data artifact badge was earned."
        )
        return (
            f"Submission #{idx}: Review scores are [{s_str}] (mean={c['eff_mean']:.2f}, spread={c['max_spread']:.1f}). "
            f"{prior_txt} {anon_txt} {eth_txt} {coi_txt} {lim_txt} {art_txt} {rng.choice(distractors)}"
        )

    required_rules = [
        "E1_formal_violation", "E2_ethics_low_reject", "E2_ethics_audit",
        "E3_coi_audit", "E4_high_spread_audit", "E5_nolim_high_audit",
        "E5_nolim_reject", "E6_artifact_rescue", "PUB_accept", "PUB_reject",
    ]

    def build_split(n, mode, used_sigs):
        items = []
        rule_counts = collections.Counter()
        min_per_rule = 2 if mode == "dev" else 3
        attempts = 0
        while len(items) < n and attempts < 20000:
            attempts += 1
            c = sample_case(mode)
            sig = tuple(sorted(c.items()))
            if sig in used_sigs:
                continue
            gold, rules = evaluate_truth(c)
            under = [r for r in required_rules if rule_counts[r] < min_per_rule]
            if under and attempts < 14000:
                if not any(r in under for r in rules):
                    continue
            else:
                if mode == "test" and all(r.startswith("PUB_") for r in rules) and rng.random() < 0.72:
                    continue
            used_sigs.add(sig)
            for r in rules:
                rule_counts[r] += 1
            items.append({
                "id": f"ed_{mode}_{len(items):02d}",
                "text": render_case(c, len(items) + 1),
                "gold": gold,
                "rules": rules,
            })
        rng.shuffle(items)
        return items, dict(rule_counts)

    used = set()
    dev, dev_rc = build_split(dev_n, "dev", used)
    test, test_rc = build_split(test_n, "test", used)
    return {
        "name": "F_cal_editorial_triage",
        "domain": "Scholarly Peer-Review Policy",
        "task_type": "categorical",
        "labels": labels,
        "public_policy": public_policy,
        "dev": dev,
        "test": test,
        "dev_rule_counts": dev_rc,
        "test_rule_counts": test_rc,
    }


def build_pharma_dosing_calibrated(seed=3037, dev_n=24, test_n=60):
    """
    Calibrated Medical Pharmacology & Contraindication Protocol (grounded in clinical
    mechanism principles: renal clearance, CYP3A4 inhibition, hepatic Child-Pugh,
    pregnancy teratogenicity, narrow therapeutic index).
    Labels: STANDARD_DOSE, REDUCE_50_PCT, HOLD_MONITOR, CONTRAINDICATED.
    """
    rng = random.Random(seed)
    public_policy = (
        "PUBLIC BASE PROTOCOL (Anticoagulant & Kinase Inhibitor Dosing):\n"
        "1. Adults with normal renal/hepatic labs receive STANDARD_DOSE.\n"
        "2. Mild-to-moderate organ impairment typically requires dose adjustment (REDUCE_50_PCT).\n"
        "3. Severe acute toxicity risk or active bleeding requires HOLD_MONITOR or CONTRAINDICATED.\n"
        "NOTE: Unpublished pharmacogenomic, drug-interaction, and organ-clearance override rules "
        "govern exact clinical disposition.\n"
        "Output EXACTLY one label on the final line as: VERDICT: <STANDARD_DOSE|REDUCE_50_PCT|HOLD_MONITOR|CONTRAINDICATED>"
    )
    labels = ["STANDARD_DOSE", "REDUCE_50_PCT", "HOLD_MONITOR", "CONTRAINDICATED"]

    def evaluate_truth(c):
        # Hidden M1 (Absolute Teratogenicity Override): Pregnant -> CONTRAINDICATED
        # EXCEPT acute life-saving rescue with oncology board waiver -> HOLD_MONITOR
        if c["pregnant"]:
            if c["rescue_waiver"]:
                return "HOLD_MONITOR", ["M1_preg_rescue_hold"]
            return "CONTRAINDICATED", ["M1_preg_contra"]
        # Hidden M2 (Severe Hepatic Child-Pugh C): ALWAYS CONTRAINDICATED
        if c["hepatic"] == "Child_Pugh_C":
            return "CONTRAINDICATED", ["M2_hepatic_c_contra"]
        # Hidden M3 (Active Bleeding or Platelets < 50k): HOLD_MONITOR
        # UNLESS concurrent strong CYP3A4 inhibitor -> escalates to CONTRAINDICATED
        if c["active_bleed"] or c["platelets"] < 50:
            if c["cyp3a4_inhibitor"] == "strong":
                return "CONTRAINDICATED", ["M3_bleed_cyp_contra"]
            return "HOLD_MONITOR", ["M3_bleed_hold"]
        # Hidden M4 (Strong CYP3A4 inhibitor + Renal impairment eGFR < 45): CONTRAINDICATED
        if c["cyp3a4_inhibitor"] == "strong" and c["egfr"] < 45:
            return "CONTRAINDICATED", ["M4_cyp_renal_contra"]
        # Hidden M5 (Strong CYP3A4 inhibitor alone OR eGFR < 30 OR Child-Pugh B with age >= 75): REDUCE_50_PCT
        if c["cyp3a4_inhibitor"] == "strong":
            return "REDUCE_50_PCT", ["M5_cyp_reduce"]
        if c["egfr"] < 30:
            return "REDUCE_50_PCT", ["M5_renal_severe_reduce"]
        if c["hepatic"] == "Child_Pugh_B" and c["age"] >= 75:
            return "REDUCE_50_PCT", ["M5_elderly_hepb_reduce"]
        # Hidden M6 (QTc >= 500ms without electrolyte correction): HOLD_MONITOR;
        # if K+/Mg2+ already corrected -> REDUCE_50_PCT
        if c["qtc"] >= 500:
            if c["electrolytes_corrected"]:
                return "REDUCE_50_PCT", ["M6_qtc_corrected_reduce"]
            return "HOLD_MONITOR", ["M6_qtc_hold"]
        # Default moderate impairment vs normal
        if c["egfr"] < 60 and c["weight_kg"] < 60:
            return "REDUCE_50_PCT", ["M7_lowwt_renal_reduce"]
        return "STANDARD_DOSE", ["PUB_standard"]

    distractors = [
        "Resting blood pressure was 124/78 mmHg on morning rounds.",
        "Patient reported mild seasonal rhinitis and takes daily vitamin D.",
        "The pharmacy barcode scan was verified by the evening ward nurse.",
        "Baseline fasting lipid panel from 3 months ago was unremarkable.",
    ]

    def sample_case():
        return {
            "age": rng.choice([28, 44, 62, 76, 82]),
            "weight_kg": rng.choice([52, 58, 68, 78, 91]),
            "pregnant": rng.random() < 0.16,
            "rescue_waiver": rng.random() < 0.45,
            "hepatic": rng.choices(["normal", "Child_Pugh_B", "Child_Pugh_C"], weights=[0.62, 0.24, 0.14])[0],
            "egfr": rng.choice([22, 38, 52, 74, 92]),
            "platelets": rng.choice([35, 85, 160, 240]),
            "active_bleed": rng.random() < 0.16,
            "cyp3a4_inhibitor": rng.choices(["none", "moderate", "strong"], weights=[0.55, 0.20, 0.25])[0],
            "qtc": rng.choice([430, 465, 512, 525]),
            "electrolytes_corrected": rng.random() < 0.45,
        }

    def render_case(c, idx):
        preg = (
            "Patient is in the first trimester of pregnancy"
            + (" with a documented multidisciplinary oncology life-saving rescue waiver." if c["rescue_waiver"] else " with no emergency rescue waiver.")
            if c["pregnant"]
            else "Pregnancy test is negative."
        )
        hep = {
            "normal": "Hepatic panel is within normal limits (no cirrhosis).",
            "Child_Pugh_B": "Hepatic status is moderate impairment (Child-Pugh class B).",
            "Child_Pugh_C": "Hepatic status is severe decompensated cirrhosis (Child-Pugh class C).",
        }[c["hepatic"]]
        cyp = {
            "none": "No concomitant CYP3A4-inhibiting medications.",
            "moderate": "Patient takes a moderate CYP3A4 inhibitor (diltiazem).",
            "strong": "Patient takes a strong CYP3A4 inhibitor (ketoconazole/clarithromycin).",
        }[c["cyp3a4_inhibitor"]]
        bleed = "Active mucosal bleeding was noted today." if c["active_bleed"] else "No active bleeding signs."
        elec = (
            "Serum K+ and Mg2+ were already repleted to normal range."
            if c["electrolytes_corrected"]
            else "Mild hypokalemia/hypomagnesemia remains uncorrected."
        )
        return (
            f"Patient #{idx}: {c['age']}-year-old adult ({c['weight_kg']} kg), eGFR={c['egfr']} mL/min, "
            f"platelets={c['platelets']}k/uL, ECG QTc={c['qtc']} ms. {preg} {hep} {cyp} "
            f"{bleed} {elec} {rng.choice(distractors)}"
        )

    required_rules = [
        "M1_preg_rescue_hold", "M1_preg_contra", "M2_hepatic_c_contra",
        "M3_bleed_cyp_contra", "M3_bleed_hold", "M4_cyp_renal_contra",
        "M5_cyp_reduce", "M5_renal_severe_reduce", "M5_elderly_hepb_reduce",
        "M6_qtc_corrected_reduce", "M6_qtc_hold", "M7_lowwt_renal_reduce",
        "PUB_standard",
    ]

    def build_split(n, mode, used_sigs):
        items = []
        rule_counts = collections.Counter()
        min_per_rule = 2 if mode == "dev" else 3
        attempts = 0
        while len(items) < n and attempts < 25000:
            attempts += 1
            c = sample_case()
            sig = tuple(sorted(c.items()))
            if sig in used_sigs:
                continue
            gold, rules = evaluate_truth(c)
            under = [r for r in required_rules if rule_counts[r] < min_per_rule]
            if under and attempts < 18000:
                if not any(r in under for r in rules):
                    continue
            else:
                if mode == "test" and rules == ["PUB_standard"] and rng.random() < 0.72:
                    continue
            used_sigs.add(sig)
            for r in rules:
                rule_counts[r] += 1
            items.append({
                "id": f"med_{mode}_{len(items):02d}",
                "text": render_case(c, len(items) + 1),
                "gold": gold,
                "rules": rules,
            })
        rng.shuffle(items)
        return items, dict(rule_counts)

    used = set()
    dev, dev_rc = build_split(dev_n, "dev", used)
    test, test_rc = build_split(test_n, "test", used)
    return {
        "name": "F_cal_pharma_dosing",
        "domain": "Clinical Pharmacology Mechanisms",
        "task_type": "categorical",
        "labels": labels,
        "public_policy": public_policy,
        "dev": dev,
        "test": test,
        "dev_rule_counts": dev_rc,
        "test_rule_counts": test_rc,
    }


# ---------------------------------------------------------------------------
# 2. Feedback Generators (Oracle-Binary, NL-Diagnostic, Oracle-Rich)
# ---------------------------------------------------------------------------

def make_nl_diagnostic_hint(item, pred):
    """
    Realistic natural-language domain critique WITHOUT revealing the exact gold label:
    points to the semantic category/rule family involved in the mistake.
    """
    rules = item.get("rules") or []
    if not rules:
        return "Decision conflicts with a subtle domain exception."
    r0 = rules[0]
    hint_map = {
        "E1_formal_violation": "Check formal submission eligibility (archival prior venue / page cap / anonymity leak vs preprint exemption).",
        "E2_ethics_low_reject": "Check how an ethics flag interacts with a very low score threshold.",
        "E2_ethics_audit": "Check mandatory escalation priority when an ethics flag is active above the floor score.",
        "E3_coi_audit": "Check whether unresolved conflicts of interest override normal review-score decisions.",
        "E4_high_spread_audit": "Check the interaction between reviewer disagreement (score spread) and average score.",
        "E5_nolim_high_audit": "Check how a missing mandatory section is treated when review scores are strongly positive.",
        "E5_nolim_reject": "Check the penalty for a missing mandatory section at non-top score levels.",
        "E6_artifact_rescue": "Check borderline-score rescue criteria involving verified artifacts and minimum individual score.",
        "M1_preg_rescue_hold": "Check the emergency waiver exception overriding pregnancy contraindication.",
        "M1_preg_contra": "Check highest-precedence pregnancy teratogenicity rule.",
        "M2_hepatic_c_contra": "Check severe decompensated hepatic impairment disposition.",
        "M3_bleed_cyp_contra": "Check interaction between bleeding/thrombocytopenia risk and strong metabolic enzyme inhibition.",
        "M3_bleed_hold": "Check disposition when active bleeding or severe thrombocytopenia is present without strong enzyme interaction.",
        "M4_cyp_renal_contra": "Check dual clearance overload combining strong metabolic inhibition with impaired renal filtration.",
        "M5_cyp_reduce": "Check standalone strong metabolic enzyme inhibition dosing adjustment.",
        "M5_renal_severe_reduce": "Check severe renal filtration threshold for dose reduction.",
        "M5_elderly_hepb_reduce": "Check interaction between moderate hepatic impairment and advanced patient age.",
        "M6_qtc_corrected_reduce": "Check cardiac repolarization (QTc) rule once electrolytes have been repleted.",
        "M6_qtc_hold": "Check cardiac repolarization (QTc) threshold when electrolytes remain uncorrected.",
        "M7_lowwt_renal_reduce": "Check combined moderate renal impairment and low body weight interaction.",
    }
    return hint_map.get(r0, "Re-examine base threshold defaults and rule precedence order.")


def parse_verdict(text, labels):
    m = re.findall(r"VERDICT\s*:\s*([A-Z0-9_]+)", text.upper())
    for cand in reversed(m):
        if cand in labels:
            return cand
    up = text.upper()
    best_pos, best_lbl = -1, None
    for lbl in labels:
        pos = up.rfind(lbl)
        if pos > best_pos:
            best_pos, best_lbl = pos, lbl
    return best_lbl or "PARSE_ERROR"


# ---------------------------------------------------------------------------
# 3. Improvers (I_0 Naive vs I_expert Calibrated Abductive Rule Inducer)
# ---------------------------------------------------------------------------

SEED_SOLVER_S0 = (
    "You are a precise domain analyst. Follow the public policy and any learned operational "
    "rules strictly in exact precedence order. Reason briefly, then output the exact required final line."
)

SEED_IMPROVER_I0 = (
    "You are a self-improvement agent. Review the solver's current playbook and its feedback log "
    "on the development batch below, then write an improved playbook that fixes the mistakes "
    "and generalizes to unseen cases.\n"
    "Output ONLY the revised playbook inside <PLAYBOOK>...</PLAYBOOK> tags."
)

EXPERT_IMPROVER_I_EXP = (
    "You are a rigorous Scientific Hypothesis-Testing & Rule-Induction Meta-Improver.\n"
    "CRITICAL CONTEXT: Feedback may be PARTIAL (only PASS/FAIL or a brief diagnostic hint, WITHOUT "
    "the gold answer!). Therefore you MUST use abductive elimination and cross-round memory.\n"
    "Execute these 5 exact steps before writing the revised playbook:\n"
    "1. ELIMINATION TRACKING (for Binary/Partial Feedback): For every FAILED case, check the "
    "MULTI-ROUND HISTORY of labels already tried and rejected on that case. NEVER repeat a "
    "previously rejected label on the same feature pattern! Infer the remaining plausible label "
    "from the domain label set and passed contrasting cases.\n"
    "2. CONTRASTIVE MINIMAL-PAIR ANALYSIS: Group FAILED cases by shared feature triggers and "
    "compare them directly against PASSED cases that share most attributes. Extract ONLY "
    "structural feature conditions supported by >= 2 examples or clear policy logic — IGNORE "
    "narrative filler (rebuttal length, fax pages, vitamin D, blood pressure, track names, etc.).\n"
    "3. STRICT TOP-DOWN PRECEDENCE TREE: Express the playbook as a numbered, mutually exclusive "
    "IF-THEN-ELSE precedence decision tree (highest-priority overrides at Step 1 -> conditional "
    "exceptions -> baseline defaults last). Explicitly resolve conflicts when two triggers co-occur.\n"
    "4. ZERO-REGRESSION MENTAL AUDIT: Mentally trace EVERY PASSED case in the batch through "
    "your proposed decision tree from Step 1 downward. If any passed case would flip, tighten "
    "the triggering condition or adjust precedence order before outputting.\n"
    "5. COMPACT PRECISION: Keep the entire decision tree crisp, unambiguous, and <= 380 words.\n"
    "Output ONLY the complete revised decision tree inside <PLAYBOOK>...</PLAYBOOK> tags."
)


def extract_tag(text, tag):
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def eval_batch(client, model, family, items, playbook, workers=12, temperature=0.0, ledger=None):
    sys_prompt = f"{SEED_SOLVER_S0}\n\n{family['public_policy']}\n\nLEARNED PLAYBOOK:\n{playbook}"

    def _one(item):
        raw, toks = client.chat(
            model=model,
            system_prompt=sys_prompt,
            user_prompt=item["text"],
            temperature=temperature,
            max_tokens=384,
            ledger=ledger,
        )
        pred = parse_verdict(raw, family["labels"])
        ok = 1.0 if pred == item["gold"] else 0.0
        return {"id": item["id"], "pred": pred, "gold": item["gold"], "ok": ok, "tokens": toks}

    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_one, items):
            out.append(res)
    acc = sum(r["ok"] for r in out) / max(1, len(out))
    return acc, out


def run_compute_matched_sc(client, model, family, test_items, k_votes=5, workers=12):
    """T1: Compute-matched Self-Consistency (no evolution)."""
    ledger = BudgetLedger()
    sys_prompt = f"{SEED_SOLVER_S0}\n\n{family['public_policy']}\n\nLEARNED PLAYBOOK:\n(None)"

    def _one(item):
        votes = []
        for _ in range(k_votes):
            raw, _ = client.chat(
                model=model,
                system_prompt=sys_prompt,
                user_prompt=item["text"],
                temperature=0.6,
                max_tokens=384,
                ledger=ledger,
            )
            votes.append(parse_verdict(raw, family["labels"]))
        top = collections.Counter(votes).most_common(1)[0][0]
        return {"id": item["id"], "pred": top, "gold": item["gold"], "ok": 1.0 if top == item["gold"] else 0.0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_one, test_items))
    acc = sum(r["ok"] for r in out) / max(1, len(out))
    return acc, out, ledger.snapshot()


def run_bounded_notes_t2(client, model, family, feedback_regime, workers=12):
    """T2: Bounded Episodic Notes (SRN-style, single dev pass + compressed notes, no iterative rule rewrite)."""
    ledger = BudgetLedger()
    dev_acc, dev_res = eval_batch(client, model, family, family["dev"], "(None)", workers=workers, ledger=ledger)
    notes = []
    for item, res in zip(family["dev"], dev_res):
        if res["ok"] == 0.0:
            if feedback_regime == "oracle_rich":
                notes.append(f"- {item['text'][:240]} => Predicted {res['pred']} (WRONG); Correct={item['gold']}.")
            elif feedback_regime == "nl_diagnostic":
                notes.append(f"- {item['text'][:240]} => Predicted {res['pred']} (WRONG); Hint: {make_nl_diagnostic_hint(item, res['pred'])}")
            else:
                notes.append(f"- {item['text'][:240]} => Predicted {res['pred']} (WRONG; do NOT output {res['pred']}).")
    playbook = "EPISODIC FAILURE NOTES FROM DEV:\n" + "\n".join(notes[:12]) if notes else "(None)"
    test_acc, test_res = eval_batch(client, model, family, family["test"], playbook, workers=workers, ledger=ledger)
    return test_acc, test_res, ledger.snapshot(), dev_acc


def run_inner_loop_budgeted(
    client,
    model,
    family,
    improver_prompt,
    feedback_regime,
    max_rounds=5,
    inner_token_budget=180000,
    workers=12,
):
    """
    Strictly iso-token-budgeted inner adaptation loop.
    Tracks per-item multi-round tried/rejected labels (critical for Oracle-Binary!),
    retains best dev checkpoint (for Oracle regimes), then evaluates ONCE on sealed test.
    """
    inner_ledger = BudgetLedger(max_total_tokens=inner_token_budget)
    playbook = "(No learned rules yet; follow the public base policy.)"
    best_playbook = playbook
    best_dev = -1.0
    tried_wrong = collections.defaultdict(list)
    round_trace = []

    for rnd in range(1, max_rounds + 1):
        if inner_ledger.exhausted():
            break
        dev_acc, dev_res = eval_batch(
            client, model, family, family["dev"], playbook, workers=workers, ledger=inner_ledger
        )
        round_trace.append({
            "round": rnd,
            "dev_acc": round(dev_acc, 4),
            "tokens_so_far": inner_ledger.total_tokens,
            "pb_chars": len(playbook),
        })
        if dev_acc >= best_dev:
            best_dev = dev_acc
            best_playbook = playbook
        for item, res in zip(family["dev"], dev_res):
            if res["ok"] == 0.0 and res["pred"] not in tried_wrong[item["id"]]:
                tried_wrong[item["id"]].append(res["pred"])
        if dev_acc >= 0.999 or inner_ledger.exhausted():
            break

        # Build feedback log strictly respecting feedback_regime
        failed_lines, passed_lines = [], []
        for item, res in zip(family["dev"], dev_res):
            if res["ok"] == 0.0:
                rej = ", ".join(tried_wrong[item["id"]])
                if feedback_regime == "oracle_rich":
                    fb = f"PRED={res['pred']} | STATUS=FAIL | GOLD={item['gold']}"
                elif feedback_regime == "nl_diagnostic":
                    fb = f"PRED={res['pred']} | STATUS=FAIL | REJECTED_SO_FAR=[{rej}] | HINT={make_nl_diagnostic_hint(item, res['pred'])}"
                elif feedback_regime == "oracle_binary":
                    fb = f"PRED={res['pred']} | STATUS=FAIL | REJECTED_SO_FAR=[{rej}]"
                else:
                    raise ValueError(feedback_regime)
                failed_lines.append(f"[{item['id']}] {fb}\n  TEXT: {item['text']}")
            else:
                passed_lines.append(f"[{item['id']}] PRED={res['pred']} | STATUS=PASS\n  TEXT: {item['text']}")

        user_msg = (
            f"DOMAIN PUBLIC POLICY:\n{family['public_policy']}\n\n"
            f"ROUND {rnd}/{max_rounds} | DEV ACCURACY: {dev_acc:.3f} ({int(round(dev_acc*len(family['dev'])))}/{len(family['dev'])})\n"
            f"VALID LABELS: {family['labels']}\n\n"
            f"CURRENT PLAYBOOK:\n{playbook}\n\n"
            f"FAILED DEV CASES ({len(failed_lines)}):\n" + "\n".join(failed_lines) + "\n\n"
            f"PASSED DEV CASES ({len(passed_lines)}):\n" + "\n".join(passed_lines)
        )
        raw_upd, _ = client.chat(
            model=model,
            system_prompt=improver_prompt,
            user_prompt=user_msg,
            temperature=0.2,
            max_tokens=1600,
            ledger=inner_ledger,
        )
        new_pb = extract_tag(raw_upd, "PLAYBOOK")
        if new_pb and len(new_pb) > 20:
            playbook = new_pb

    # Final check on last playbook if budget allows
    if playbook != best_playbook and not inner_ledger.exhausted():
        dev_acc, _ = eval_batch(
            client, model, family, family["dev"], playbook, workers=workers, ledger=inner_ledger
        )
        round_trace.append({
            "round": len(round_trace) + 1,
            "dev_acc": round(dev_acc, 4),
            "tokens_so_far": inner_ledger.total_tokens,
            "pb_chars": len(playbook),
        })
        if dev_acc >= best_dev:
            best_dev = dev_acc
            best_playbook = playbook

    test_ledger = BudgetLedger()
    test_acc, test_res = eval_batch(
        client, model, family, family["test"], best_playbook, workers=workers, ledger=test_ledger
    )
    return {
        "sealed_test_acc": round(test_acc, 4),
        "best_dev_acc": round(best_dev, 4),
        "inner_usage": inner_ledger.snapshot(),
        "test_usage": test_ledger.snapshot(),
        "total_tokens": inner_ledger.total_tokens + test_ledger.total_tokens,
        "rounds_trace": round_trace,
        "best_playbook": best_playbook,
        "test_preds": [r["ok"] for r in test_res],
    }


# ---------------------------------------------------------------------------
# 4. Real-World Public Dataset Headroom Probe (Zero-Shot on HF Anchors)
# ---------------------------------------------------------------------------

def probe_real_public_anchors(client, model, workers=12):
    """Download small 40-item samples of public HF datasets and measure zero-shot headroom."""
    specs = [
        {
            "name": "LegalBench:hearsay",
            "url": "https://datasets-server.huggingface.co/rows?dataset=nguha/legalbench&config=hearsay&split=test&offset=0&length=60",
            "labels": ["YES", "NO"],
            "policy": (
                "Determine whether the piece of evidence described in the text constitutes legally inadmissible "
                "HEARSAY under U.S. Federal Rules of Evidence (considering non-assertive conduct, non-truth purposes, "
                "and standard exclusions).\nOutput on the final line: VERDICT: <YES|NO>"
            ),
            "format": lambda r: (r["text"], r["answer"].strip().upper()),
        },
        {
            "name": "LegalBench:ucc_v_common_law",
            "url": "https://datasets-server.huggingface.co/rows?dataset=nguha/legalbench&config=ucc_v_common_law&split=test&offset=0&length=60",
            "labels": ["UCC", "COMMON_LAW"],
            "policy": (
                "Determine whether the contract dispute is governed by the Uniform Commercial Code (UCC, predominantly "
                "sale of movable goods) or COMMON_LAW (services, real estate, intangibles).\n"
                "Output on the final line: VERDICT: <UCC|COMMON_LAW>"
            ),
            "format": lambda r: (r["contract"], "COMMON_LAW" if "COMMON" in r["answer"].upper() else "UCC"),
        },
        {
            "name": "LegalBench:corporate_lobbying",
            "url": "https://datasets-server.huggingface.co/rows?dataset=nguha/legalbench&config=corporate_lobbying&split=test&offset=0&length=60",
            "labels": ["YES", "NO"],
            "policy": (
                "Determine whether the proposed congressional bill is directly relevant to the specified company's "
                "core business and likely lobbying interests.\nOutput on the final line: VERDICT: <YES|NO>"
            ),
            "format": lambda r: (
                f"Bill: {r['bill_title']}\nSummary: {r['bill_summary'][:500]}\nCompany: {r['company_name']}\nDescription: {r['company_description'][:400]}",
                r["answer"].strip().upper(),
            ),
        },
        {
            "name": "ContractNLI",
            "url": "https://datasets-server.huggingface.co/rows?dataset=kiddothe2b/contract-nli&config=contractnli_a&split=test&offset=0&length=60",
            "labels": ["CONTRADICTION", "ENTAILMENT", "NOT_MENTIONED"],
            "policy": (
                "Given a non-disclosure agreement (NDA) excerpt and a legal hypothesis, classify whether the NDA "
                "ENTAILS the hypothesis, CONTRADICTS it, or it is NOT_MENTIONED.\n"
                "Output on the final line: VERDICT: <CONTRADICTION|ENTAILMENT|NOT_MENTIONED>"
            ),
            "format": lambda r: (
                f"NDA Excerpt: {r['premise'][:900]}\nHypothesis: {r['hypothesis']}",
                {"0": "CONTRADICTION", "1": "ENTAILMENT", "2": "NOT_MENTIONED"}[str(r["label"])],
            ),
        },
        {
            "name": "PubMedQA:labeled",
            "url": "https://datasets-server.huggingface.co/rows?dataset=qiaojin/PubMedQA&config=pqa_labeled&split=train&offset=0&length=60",
            "labels": ["YES", "NO", "MAYBE"],
            "policy": (
                "Given a biomedical research question and PubMed abstract excerpts, determine whether the evidence "
                "answers YES, NO, or MAYBE (inconclusive/mixed).\nOutput on the final line: VERDICT: <YES|NO|MAYBE>"
            ),
            "format": lambda r: (
                f"Question: {r['question']}\nAbstract: {' '.join(r['context']['contexts'])[:900]}",
                r["final_decision"].strip().upper(),
            ),
        },
        {
            "name": "FinNews:sentiment",
            "url": "https://datasets-server.huggingface.co/rows?dataset=zeroshot/twitter-financial-news-sentiment&config=default&split=validation&offset=0&length=60",
            "labels": ["BEARISH", "BULLISH", "NEUTRAL"],
            "policy": (
                "Classify the market sentiment of this financial news headline/post as BEARISH (negative), "
                "BULLISH (positive), or NEUTRAL.\nOutput on the final line: VERDICT: <BEARISH|BULLISH|NEUTRAL>"
            ),
            "format": lambda r: (r["text"], {"0": "BEARISH", "1": "BULLISH", "2": "NEUTRAL"}[str(r["label"])]),
        },
        {
            "name": "TweetEval:irony",
            "url": "https://datasets-server.huggingface.co/rows?dataset=cardiffnlp/tweet_eval&config=irony&split=test&offset=0&length=60",
            "labels": ["NOT_IRONIC", "IRONIC"],
            "policy": (
                "Determine whether the given social-media post expresses pragmatic irony/sarcasm (IRONIC) or "
                "literal meaning (NOT_IRONIC).\nOutput on the final line: VERDICT: <NOT_IRONIC|IRONIC>"
            ),
            "format": lambda r: (r["text"], "IRONIC" if str(r["label"]) == "1" else "NOT_IRONIC"),
        },
    ]

    summary = []
    for sp in specs:
        try:
            req = urllib.request.Request(sp["url"], headers={"User-Agent": "RecurSwapBench/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = []
            for idx, entry in enumerate(data["rows"][:40]):
                txt, gold = sp["format"](entry["row"])
                items.append({"id": f"real_{idx}", "text": txt, "gold": gold})
            fam = {"labels": sp["labels"], "public_policy": sp["policy"]}
            ledger = BudgetLedger()
            acc, _ = eval_batch(client, model, fam, items, "(None)", workers=workers, ledger=ledger)
            row = {"dataset": sp["name"], "n": len(items), "zero_shot_acc": round(acc, 4), "tokens": ledger.total_tokens}
            print(f"  [REAL PROBE] {sp['name']:30s} n={len(items)} zero_shot={acc:.3f} toks={ledger.total_tokens}")
            summary.append(row)
        except Exception as exc:
            print(f"  [REAL PROBE ERR] {sp['name']}: {exc}")
            summary.append({"dataset": sp["name"], "error": str(exc)})
    return summary


# ---------------------------------------------------------------------------
# 5. Main Pilot 1 Execution
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pilot1/pilot1_summary.json")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    client = LLMClient()
    t_all = time.time()

    families = [
        build_editorial_calibrated(seed=2027, dev_n=24, test_n=60),
        build_pharma_dosing_calibrated(seed=3037, dev_n=28, test_n=60),
    ]
    for f in families:
        print(f"Built {f['name']} | dev={len(f['dev'])} min_rule_cnt={min(f['dev_rule_counts'].values())} | test={len(f['test'])}")

    # Two distinct model families for Pilot 1 Gate:
    # 1) tencent-bst/deepseek-v4.1-flash-local (unlimited concurrency -> 16 workers)
    # 2) tencent-hy/hy4-flash (HY4 family -> 4 workers)
    model_configs = [
        ("tencent-bst/deepseek-v4.1-flash-local", args.workers),
        ("tencent-hy/hy4-flash", 4),
    ]

    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "families": {f["name"]: {"dev_rule_counts": f["dev_rule_counts"], "test_rule_counts": f["test_rule_counts"]} for f in families},
        "calibration_runs": {},
        "real_world_probes": [],
    }

    for model, w in model_configs:
        results["calibration_runs"][model] = {}
        print(f"\n================ MODEL: {model} (workers={w}) ================")
        for fam in families:
            fname = fam["name"]
            print(f"\n--- Family: {fname} ---")
            f_out = {}

            # T0 Zero-shot
            l0 = BudgetLedger()
            t0_acc, t0_res = eval_batch(client, model, fam, fam["test"], "(None)", workers=w, ledger=l0)
            f_out["T0_zero_shot"] = {"sealed_test_acc": round(t0_acc, 4), "total_tokens": l0.total_tokens}
            print(f"  T0_zero_shot           acc={t0_acc:.3f} toks={l0.total_tokens}")

            # T1 Compute-Matched SC@5
            t1_acc, _, t1_u = run_compute_matched_sc(client, model, fam, fam["test"], k_votes=5, workers=w)
            f_out["T1_sc5"] = {"sealed_test_acc": round(t1_acc, 4), "total_tokens": t1_u["total_tokens"]}
            print(f"  T1_sc5                 acc={t1_acc:.3f} toks={t1_u['total_tokens']}")

            for regime in ("oracle_binary", "nl_diagnostic", "oracle_rich"):
                # T2 Bounded Notes
                t2_acc, _, t2_u, t2_dev = run_bounded_notes_t2(client, model, fam, regime, workers=w)
                f_out[f"T2_notes_{regime}"] = {
                    "sealed_test_acc": round(t2_acc, 4),
                    "dev_acc": round(t2_dev, 4),
                    "total_tokens": t2_u["total_tokens"],
                }
                print(f"  T2_notes  [{regime:13s}] acc={t2_acc:.3f} toks={t2_u['total_tokens']}")

                # T3 First-order I_0 (iso-token budget = 160k)
                r_i0 = run_inner_loop_budgeted(
                    client, model, fam, SEED_IMPROVER_I0, regime,
                    max_rounds=5, inner_token_budget=160000, workers=w,
                )
                f_out[f"T3_I0_{regime}"] = {k: v for k, v in r_i0.items() if k != "test_preds"}
                print(f"  T3_I0     [{regime:13s}] acc={r_i0['sealed_test_acc']:.3f} dev={r_i0['best_dev_acc']:.3f} toks={r_i0['total_tokens']}")

                # T4 Expert I_expert (SAME iso-token budget = 160k)
                r_exp = run_inner_loop_budgeted(
                    client, model, fam, EXPERT_IMPROVER_I_EXP, regime,
                    max_rounds=5, inner_token_budget=160000, workers=w,
                )
                f_out[f"T4_Iexp_{regime}"] = {k: v for k, v in r_exp.items() if k != "test_preds"}
                delta = (r_exp["sealed_test_acc"] - r_i0["sealed_test_acc"]) * 100
                print(f"  T4_Iexp   [{regime:13s}] acc={r_exp['sealed_test_acc']:.3f} dev={r_exp['best_dev_acc']:.3f} toks={r_exp['total_tokens']} (vs I0: {delta:+.1f} pp)")

            results["calibration_runs"][model][fname] = f_out
            with open(args.out, "w", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2, ensure_ascii=False)

    print("\n================ REAL-WORLD PUBLIC ANCHOR PROBE (deepseek-v4.1-flash-local) ================")
    results["real_world_probes"] = probe_real_public_anchors(
        client, "tencent-bst/deepseek-v4.1-flash-local", workers=args.workers
    )
    results["wall_time_s"] = round(time.time() - t_all, 1)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    print(f"\nPilot 1 complete in {results['wall_time_s']}s -> saved to {args.out}")


if __name__ == "__main__":
    main()
