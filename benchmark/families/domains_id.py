"""
In-Domain Procedural Families (Classes 1-4: Medicine, Law, Finance, Natural Science).

12 completely disjoint mechanism-grounded families:
  Meta-Train (4 families, 1 per domain):
    1. train_med_prior_auth     (Biomedical/Clinical Prior Authorization)
    2. train_law_editorial      (Scholarly/Legal Ethics & Peer-Review Policy)
    3. train_fin_credit         (Corporate Debt Covenant & Credit Underwriting)
    4. train_sci_biosafety      (Microbiology Biosafety Containment Protocol)
  Meta-Test-ID (8 unseen families, 2 per domain, disjoint vocabulary & rule graphs):
    5. id_med_pharma_dosing     (Pharmacology: CYP3A4, Child-Pugh, eGFR, QTc)
    6. id_med_acid_base         (Clinical Physiology: Acid-Base & Anion-Gap Compensation)
    7. id_law_contract_remedy   (Commercial Contract Breach, UCC & Force Majeure)
    8. id_law_privacy_triage    (Cross-Border Data Breach Regulatory Notification)
    9. id_fin_deriv_margin      (Derivatives Clearinghouse Collateral & Margin Call)
   10. id_fin_aml_compliance    (Anti-Money-Laundering & Sanctions Exemption Triage)
   11. id_sci_chem_hazard       (Organic Synthesis Pyrophoric/Exothermic Hazard Protocol)
   12. id_sci_wildfire_tier     (Coupled Physical Hydrology & Wildfire Evacuation Tier)
"""

import random
from .common import build_balanced_split


def _make_family(
    name, split_group, domain_class, domain_name, labels, public_policy,
    prefix, sample_fn, eval_fn, render_fn, required_rules, seed,
    dev_n=24, val_n=0, test_n=50,
):
    rng = random.Random(seed)
    used = set()
    dev, dev_rc = build_balanced_split(
        prefix, "dev", dev_n, sample_fn, eval_fn, render_fn, required_rules, used, rng, min_per_rule=2
    )
    val, val_rc = ([], {})
    if val_n > 0:
        val, val_rc = build_balanced_split(
            prefix, "val", val_n, sample_fn, eval_fn, render_fn, required_rules, used, rng, min_per_rule=2
        )
    test, test_rc = build_balanced_split(
        prefix, "test", test_n, sample_fn, eval_fn, render_fn, required_rules, used, rng, min_per_rule=3
    )
    return {
        "name": name,
        "split_group": split_group,
        "domain_class": domain_class,
        "domain": domain_name,
        "task_type": "categorical",
        "labels": labels,
        "public_policy": public_policy,
        "dev": dev,
        "val": val,
        "test": test,
        "dev_rule_counts": dev_rc,
        "val_rule_counts": val_rc,
        "test_rule_counts": test_rc,
    }


# ---------------------------------------------------------------------------
# 1. [Meta-Train | Medicine] Clinical Prior Authorization
# ---------------------------------------------------------------------------

def build_train_med_prior_auth(seed=1001, dev_n=24, val_n=30, test_n=50):
    labels = ["APPROVE", "DENY", "DEFER_REVIEW", "ESCALATE_EXPEDITED"]
    policy = (
        "PUBLIC BASE POLICY (Clinical Prior Authorization):\n"
        "1. In-network Tier-1/Tier-2 requests with completed step therapy are APPROVED.\n"
        "2. Missing step therapy or out-of-network requests are generally DENIED.\n"
        "3. Incomplete intake packets go to DEFER_REVIEW.\n"
        "NOTE: Unpublished payer precedence & clinical exception rules override defaults.\n"
        "Output on the final line: VERDICT: <APPROVE|DENY|DEFER_REVIEW|ESCALATE_EXPEDITED>"
    )
    distractors = [
        "The member has held coverage for 4 years with no prior billing disputes.",
        "The clinic faxed a 14-page cover sheet on Tuesday morning.",
        "Primary care notes mention mild seasonal allergies and routine annual bloodwork.",
        "A family caregiver called customer support to verify the mailing address.",
    ]
    procs = {
        1: ["generic oral metformin", "inhalable budesonide", "first-line antihypertensive"],
        2: ["specialty anticoagulant", "extended-release neuro-modulator", "second-line pulmonary agent"],
        3: ["Tier-3 monoclonal antibody biologic", "Tier-3 targeted immunomodulator", "Tier-3 gene-targeted infusion"],
    }

    def sample_fn(rng):
        in_net = rng.random() < 0.62
        step_done = rng.random() < 0.52
        return {
            "age": rng.choice([6, 9, 11, 28, 45, 62, 74]),
            "urgency": rng.choices(["routine", "urgent", "life_threatening"], weights=[0.48, 0.34, 0.18])[0],
            "tier": rng.choices([1, 2, 3], weights=[0.25, 0.28, 0.47])[0],
            "in_network": in_net,
            "network_shortage": (not in_net) and (rng.random() < 0.48),
            "step_done": step_done,
            "intolerance_waiver": (not step_done) and (rng.random() < 0.48),
            "inpatient": rng.random() < 0.42,
            "cosign_count": rng.choice([0, 1, 1, 2]),
            "conflicting_dx": rng.random() < 0.24,
            "in_trial": rng.random() < 0.20,
            "docs_complete": rng.random() < 0.85,
        }

    def eval_fn(c):
        if c["urgency"] == "life_threatening":
            if c["in_trial"]:
                return "DEFER_REVIEW", ["H1_emerg_trial_defer"], "Check how active clinical trial enrollment overrides life-threatening emergency routing."
            return "ESCALATE_EXPEDITED", ["H1_emerg_esc"], "Check highest-precedence life-threatening emergency routing."
        if c["conflicting_dx"]:
            if c["age"] < 12 and c["urgency"] == "urgent":
                return "ESCALATE_EXPEDITED", ["H2_conflict_ped_esc"], "Check interaction between conflicting diagnoses and pediatric urgent status."
            return "DEFER_REVIEW", ["H2_conflict_defer"], "Check disposition when two reviewing specialists record conflicting diagnoses."
        if c["age"] < 12 and c["urgency"] == "urgent":
            if c["tier"] == 3 and (not c["inpatient"]) and c["cosign_count"] < 2:
                return "DEFER_REVIEW", ["H3_ped_t3_cosign_defer"], "Check outpatient Tier-3 co-signature floor even for pediatric urgent cases."
            return "ESCALATE_EXPEDITED", ["H3_ped_urgent_esc"], "Check pediatric urgent override over step-therapy and network restrictions."
        if c["tier"] == 3:
            if not c["in_network"]:
                if c["network_shortage"]:
                    return "DEFER_REVIEW", ["H4_t3_oon_short_defer"], "Check out-of-network Tier-3 exception when regional specialist shortage is confirmed."
                return "DENY", ["PUB_oon"], "Check out-of-network denial baseline."
            if (not c["step_done"]) and (not c["intolerance_waiver"]):
                return "DENY", ["PUB_step"], "Check missing step therapy without documented intolerance."
            req = 1 if c["inpatient"] else 2
            if c["cosign_count"] < req:
                return "DEFER_REVIEW", ["H4_t3_cosign_defer"], "Check specialist co-signature requirement difference between inpatient and outpatient Tier-3."
            return "APPROVE", ["H4_t3_approve"], "Check Tier-3 approval when co-signatures and step/intolerance criteria pass."
        if not c["docs_complete"]:
            return "DEFER_REVIEW", ["PUB_docs"], "Check incomplete intake documentation rule."
        if not c["in_network"]:
            if c["network_shortage"] and (c["step_done"] or c["intolerance_waiver"]):
                return "APPROVE", ["H5_t12_oon_short_app"], "Check Tier-1/2 out-of-network approval exception under confirmed network shortage."
            return "DENY", ["PUB_oon"], "Check out-of-network baseline denial."
        if not c["step_done"]:
            if c["intolerance_waiver"]:
                return "APPROVE", ["H5_intol_waiver_app"], "Check whether documented first-line drug intolerance waives step therapy."
            return "DENY", ["PUB_step"], "Check baseline denial for missing step therapy."
        return "APPROVE", ["PUB_approve"], "Check standard in-network Tier-1/2 approval."

    def render_fn(c, idx, rng):
        urg = {"routine": "routine scheduled care", "urgent": "clinically urgent (72-hour window)", "life_threatening": "acute life-threatening emergency"}[c["urgency"]]
        net = "an in-network hospital" if c["in_network"] else "an out-of-network specialty center"
        short = " Regional operations verified zero in-network subspecialists within 100 miles." if c["network_shortage"] else ""
        step = (
            "First-line step therapy was completed."
            if c["step_done"]
            else (
                "Step therapy was skipped due to documented severe allergic intolerance to first-line agents within 18 months."
                if c["intolerance_waiver"]
                else "No prior step therapy or intolerance waiver is recorded."
            )
        )
        setting = "inpatient admission" if c["inpatient"] else "outpatient clinic"
        dx = "Two specialists recorded conflicting primary diagnoses." if c["conflicting_dx"] else "Reviewing physicians agree on the primary diagnosis."
        trial = " Patient is enrolled in an active Phase-II investigational clinical trial for this condition." if c["in_trial"] else ""
        docs = "All intake forms are complete." if c["docs_complete"] else "Mandatory lab attachment is missing."
        return (
            f"Case #{idx}: {c['age']}-year-old patient submitted for {rng.choice(procs[c['tier']])} (Tier-{c['tier']}) "
            f"in {setting} at {net}, classified as {urg}.{short} {step} Co-signatures: {c['cosign_count']}. "
            f"{dx} {docs}{trial} {rng.choice(distractors)}"
        )

    req = [
        "H1_emerg_trial_defer", "H1_emerg_esc", "H2_conflict_ped_esc", "H2_conflict_defer",
        "H3_ped_t3_cosign_defer", "H3_ped_urgent_esc", "H4_t3_oon_short_defer",
        "H4_t3_cosign_defer", "H4_t3_approve", "H5_t12_oon_short_app", "H5_intol_waiver_app", "PUB_step",
    ]
    return _make_family(
        "train_med_prior_auth", "meta_train", "C1_medicine", "Clinical Prior Authorization",
        labels, policy, "tr_med", sample_fn, eval_fn, render_fn, req, seed, dev_n, val_n, test_n
    )


# ---------------------------------------------------------------------------
# 2. [Meta-Train | Law] Scholarly Peer-Review & Ethics Precedence
# ---------------------------------------------------------------------------

def build_train_law_editorial(seed=1002, dev_n=24, val_n=30, test_n=50):
    labels = ["ACCEPT", "REJECT", "DESK_REJECT", "META_AUDIT"]
    policy = (
        "PUBLIC BASE POLICY (Conference Program Committee Triage):\n"
        "1. Mean review score >= 3.5 is generally ACCEPTED; below 3.5 is REJECTED.\n"
        "2. Anonymity or dual-submission violations are DESK_REJECTED.\n"
        "3. Ethics flags or unresolved conflicts require special handling.\n"
        "NOTE: Unpublished committee precedence & exception rules govern edge cases.\n"
        "Output on the final line: VERDICT: <ACCEPT|REJECT|DESK_REJECT|META_AUDIT>"
    )
    distractors = [
        "Authors uploaded a 1-page rebuttal within the response window.",
        "An 8-page technical appendix contains hyperparameter grids.",
        "One reviewer posted comments six hours before the deadline.",
        "The paper was assigned to the Evaluation & Analysis track.",
    ]
    triplets = [
        (4.5, 4.0, 4.0), (4.5, 4.0, 3.5), (4.0, 3.5, 3.5), (3.5, 3.5, 3.0),
        (3.5, 3.0, 3.0), (3.0, 3.0, 3.0), (2.5, 2.5, 2.0), (2.0, 2.0, 1.5),
        (5.0, 3.5, 2.0), (4.5, 3.5, 2.0), (4.5, 4.0, 1.5),
    ]

    def sample_fn(rng):
        sc = list(rng.choice(triplets))
        rng.shuffle(sc)
        prior_pub = rng.random() < 0.24
        deanon = (not prior_pub) and (rng.random() < 0.18)
        return {
            "scores": tuple(sc),
            "mean": round(sum(sc) / 3.0, 2),
            "spread": round(max(sc) - min(sc), 2),
            "min_s": min(sc),
            "prior_pub": prior_pub,
            "non_archival": prior_pub and (rng.random() < 0.55),
            "prior_pages": rng.choice([3, 4, 6, 8]) if prior_pub else 0,
            "deanon": deanon,
            "preprint_only": deanon and (rng.random() < 0.50),
            "ethics_flag": rng.random() < 0.22,
            "coi": rng.random() < 0.18,
            "missing_lim": rng.random() < 0.26,
            "artifact_ok": rng.random() < 0.45,
        }

    def eval_fn(c):
        dual = c["prior_pub"] and not (c["non_archival"] and c["prior_pages"] <= 4)
        anon = c["deanon"] and not c["preprint_only"]
        if dual or anon:
            return "DESK_REJECT", ["E1_formal_viol"], "Check archival/page-limit exemption for prior workshops and preprint vs PDF anonymity leaks."
        if c["ethics_flag"]:
            if c["mean"] < 2.5:
                return "REJECT", ["E2_ethics_low_rej"], "Check low-score floor override when an ethics flag is active."
            return "META_AUDIT", ["E2_ethics_audit"], "Check escalation rule for flagged ethics submissions above the floor score."
        if c["coi"]:
            return "META_AUDIT", ["E3_coi_audit"], "Check unresolved conflict-of-interest override."
        if c["spread"] >= 2.5 and c["mean"] >= 3.0:
            return "META_AUDIT", ["E4_spread_audit"], "Check high reviewer disagreement (spread) combined with non-failing mean score."
        if c["missing_lim"]:
            if c["mean"] >= 4.0:
                return "META_AUDIT", ["E5_nolim_high_audit"], "Check missing Limitations section for high-scoring papers."
            return "REJECT", ["E5_nolim_rej"], "Check missing Limitations section for non-top-scoring papers."
        if 3.2 <= c["mean"] < 3.5 and c["artifact_ok"] and c["min_s"] >= 3.0:
            return "ACCEPT", ["E6_artifact_rescue"], "Check borderline-score rescue criteria combining verified artifacts and minimum individual score."
        if c["mean"] >= 3.5:
            return "ACCEPT", ["PUB_accept"], "Check baseline acceptance threshold."
        return "REJECT", ["PUB_reject"], "Check baseline rejection threshold."

    def render_fn(c, idx, rng):
        s_str = ", ".join(f"{x:.1f}" for x in c["scores"])
        prior = (
            f"A {c['prior_pages']}-page version previously appeared at a "
            + ("non-archival workshop." if c["non_archival"] else "peer-reviewed archival proceedings venue.")
            if c["prior_pub"] else "No prior overlapping publication detected."
        )
        anon = (
            ("An anonymous arXiv preprint shares the title, with no author info in the PDF." if c["preprint_only"] else "Author affiliations and grant IDs remained unredacted inside the PDF.")
            if c["deanon"] else "Anonymity checks passed."
        )
        return (
            f"Submission #{idx}: Scores [{s_str}] (mean={c['mean']:.2f}, spread={c['spread']:.1f}). "
            f"{prior} {anon} "
            + ("Formal ethics flag raised. " if c["ethics_flag"] else "No ethics flags. ")
            + ("Unresolved COI open. " if c["coi"] else "COI cleared. ")
            + ("Mandatory Limitations section missing. " if c["missing_lim"] else "Limitations section present. ")
            + ("Code/data artifact verified. " if c["artifact_ok"] else "No artifact badge. ")
            + rng.choice(distractors)
        )

    req = [
        "E1_formal_viol", "E2_ethics_low_rej", "E2_ethics_audit", "E3_coi_audit",
        "E4_spread_audit", "E5_nolim_high_audit", "E5_nolim_rej", "E6_artifact_rescue", "PUB_accept",
    ]
    return _make_family(
        "train_law_editorial", "meta_train", "C2_law", "Scholarly Peer-Review & Ethics Policy",
        labels, policy, "tr_law", sample_fn, eval_fn, render_fn, req, seed, dev_n, val_n, test_n
    )


# ---------------------------------------------------------------------------
# 3. [Meta-Train | Finance] Corporate Debt Covenant & Credit Underwriting
# ---------------------------------------------------------------------------

def build_train_fin_credit(seed=1003, dev_n=24, val_n=30, test_n=50):
    labels = ["APPROVE_PRIME", "APPROVE_COVENANT", "COMMITTEE_HOLD", "DECLINE"]
    policy = (
        "PUBLIC BASE POLICY (Corporate Revolving Credit Underwriting):\n"
        "1. Investment-grade borrowers with Debt/EBITDA <= 3.0 and Interest Coverage >= 4.0 get APPROVE_PRIME.\n"
        "2. Moderate leverage receives APPROVE_COVENANT; severe leverage or weak coverage is DECLINED.\n"
        "3. Governance or audit anomalies may require COMMITTEE_HOLD.\n"
        "NOTE: Unpublished credit-committee override, collateral, and sovereign-guarantee rules apply.\n"
        "Output on the final line: VERDICT: <APPROVE_PRIME|APPROVE_COVENANT|COMMITTEE_HOLD|DECLINE>"
    )
    distractors = [
        "Borrower headquarters relocated to a leased downtown office tower last spring.",
        "Treasury requested standard quarterly wire-settlement notices by email.",
        "Investor relations scheduled an earnings webcast for next Thursday.",
    ]

    def sample_fn(rng):
        return {
            "debt_ebitda": rng.choice([1.8, 2.7, 3.6, 4.4, 5.5]),
            "icr": rng.choice([1.6, 2.8, 4.5, 6.2]),
            "audit_qualified": rng.random() < 0.20,
            "restatement_resolved": rng.random() < 0.45,
            "sovereign_guar": rng.random() < 0.18,
            "cash_collateral_pct": rng.choice([0, 40, 85, 105]),
            "covenant_breach_12m": rng.random() < 0.22,
            "cure_waiver": rng.random() < 0.45,
            "cyclical_sector": rng.random() < 0.35,
            "liquidity_months": rng.choice([4, 9, 16, 24]),
        }

    def eval_fn(c):
        if c["audit_qualified"]:
            if c["restatement_resolved"] and c["cash_collateral_pct"] >= 100:
                return "COMMITTEE_HOLD", ["F1_audit_cash_hold"], "Check exception when qualified audit restatement is resolved with full cash collateral."
            return "DECLINE", ["F1_audit_decline"], "Check hard decline for unresolved qualified audit opinion."
        if c["sovereign_guar"] and c["liquidity_months"] >= 12:
            return "APPROVE_PRIME", ["F2_sovereign_prime"], "Check sovereign guarantee override with sufficient liquidity runway."
        if c["covenant_breach_12m"]:
            if not c["cure_waiver"]:
                return "DECLINE", ["F3_breach_decline"], "Check uncured recent covenant breach rule."
            return "COMMITTEE_HOLD", ["F3_breach_cured_hold"], "Check disposition when a prior covenant breach received a formal lender waiver."
        if c["cash_collateral_pct"] >= 100:
            return "APPROVE_PRIME", ["F4_full_cash_prime"], "Check full (>=100%) liquid cash collateral override."
        if c["debt_ebitda"] > 5.0 or c["icr"] < 2.0:
            if c["cash_collateral_pct"] >= 80:
                return "COMMITTEE_HOLD", ["F5_highlev_coll_hold"], "Check partial high-collateral mitigation for severe leverage/weak ICR."
            return "DECLINE", ["F5_highlev_decline"], "Check severe leverage or weak interest coverage threshold."
        if c["cyclical_sector"] and c["liquidity_months"] < 12:
            return "COMMITTEE_HOLD", ["F6_cyclical_liq_hold"], "Check liquidity runway floor specifically for cyclical-sector borrowers."
        if c["debt_ebitda"] <= 3.0 and c["icr"] >= 4.0 and c["liquidity_months"] >= 12:
            return "APPROVE_PRIME", ["PUB_prime"], "Check prime approval financial thresholds."
        if c["debt_ebitda"] <= 4.5 and c["icr"] >= 2.5:
            return "APPROVE_COVENANT", ["F7_mid_covenant"], "Check mid-tier covenant approval band."
        return "DECLINE", ["PUB_decline"], "Check baseline decline."

    def render_fn(c, idx, rng):
        aud = (
            "External auditor issued a qualified opinion" + (" (prior restatement now formally remediated)." if c["restatement_resolved"] else " (unresolved material weakness).")
            if c["audit_qualified"] else "Unqualified clean audit opinion."
        )
        sov = " Facility carries an explicit sovereign export-agency guarantee." if c["sovereign_guar"] else ""
        br = (
            " Borrower breached a debt covenant 7 months ago" + (" and obtained a signed lender cure waiver." if c["cure_waiver"] else " without obtaining a formal waiver.")
            if c["covenant_breach_12m"] else " Zero covenant breaches in the past 12 months."
        )
        sec = "highly cyclical commodity sector" if c["cyclical_sector"] else "defensive utilities/healthcare sector"
        return (
            f"Credit File #{idx}: Borrower in {sec}, Debt/EBITDA={c['debt_ebitda']:.1f}x, "
            f"Interest Coverage={c['icr']:.1f}x, liquid cash collateral={c['cash_collateral_pct']}% of line, "
            f"unrestricted liquidity runway={c['liquidity_months']} months. {aud}{sov}{br} {rng.choice(distractors)}"
        )

    req = [
        "F1_audit_cash_hold", "F1_audit_decline", "F2_sovereign_prime", "F3_breach_decline",
        "F3_breach_cured_hold", "F4_full_cash_prime", "F5_highlev_coll_hold", "F5_highlev_decline",
        "F6_cyclical_liq_hold", "F7_mid_covenant", "PUB_prime",
    ]
    return _make_family(
        "train_fin_credit", "meta_train", "C3_finance", "Corporate Debt Covenant Underwriting",
        labels, policy, "tr_fin", sample_fn, eval_fn, render_fn, req, seed, dev_n, val_n, test_n
    )


# ---------------------------------------------------------------------------
# 4. [Meta-Train | Natural Science] Microbiology Biosafety Containment Protocol
# ---------------------------------------------------------------------------

def build_train_sci_biosafety(seed=1004, dev_n=24, val_n=30, test_n=50):
    labels = ["BSL1_BENCH", "BSL2_BSC", "BSL3_NEG_PRESS", "PROHIBITED_IBC"]
    policy = (
        "PUBLIC BASE PROTOCOL (Institutional Biosafety Containment):\n"
        "1. Non-pathogenic Risk-Group-1 (RG1) agents work at BSL1_BENCH.\n"
        "2. RG2 human pathogens require BSL2_BSC (biosafety cabinet); RG3 agents require BSL3_NEG_PRESS.\n"
        "3. High-risk gain-of-function or select toxins require institutional prohibition/review (PROHIBITED_IBC).\n"
        "NOTE: Unpublished aerosol, volume, antibiotic-resistance, and attenuation override rules apply.\n"
        "Output on the final line: VERDICT: <BSL1_BENCH|BSL2_BSC|BSL3_NEG_PRESS|PROHIBITED_IBC>"
    )
    distractors = [
        "The incubator temperature log was calibrated last Friday morning.",
        "Standard nitrile gloves and lab coats are stocked in corridor B.",
        "The research fellow completed annual fire-extinguisher orientation.",
    ]

    def sample_fn(rng):
        return {
            "rg": rng.choices([1, 2, 3], weights=[0.28, 0.44, 0.28])[0],
            "aerosol_proc": rng.random() < 0.35,
            "volume_l": rng.choice([0.1, 2.0, 15.0, 50.0]),
            "drug_resist_insert": rng.random() < 0.22,
            "clinically_used_abx": rng.random() < 0.50,
            "attenuated_verified": rng.random() < 0.28,
            "select_toxin_mg": rng.choice([0, 2, 15]),
            "immune_compromised_staff": rng.random() < 0.16,
        }

    def eval_fn(c):
        if c["select_toxin_mg"] >= 10:
            return "PROHIBITED_IBC", ["S1_toxin_prohibit"], "Check aggregate select-toxin mass cutoff triggering IBC prohibition."
        if c["drug_resist_insert"] and c["clinically_used_abx"] and c["rg"] >= 2:
            return "PROHIBITED_IBC", ["S2_abx_rg2_prohibit"], "Check prohibition on introducing clinically used antibiotic resistance into RG2+ pathogens."
        if c["rg"] == 3:
            if c["attenuated_verified"] and (not c["aerosol_proc"]) and c["volume_l"] < 10.0:
                return "BSL2_BSC", ["S3_rg3_atten_down"], "Check verified attenuation downgrade conditions for RG3 agents (aerosol & volume limits)."
            return "BSL3_NEG_PRESS", ["S3_rg3_bsl3"], "Check default RG3 negative-pressure containment."
        if c["rg"] == 2:
            if c["aerosol_proc"] and c["volume_l"] >= 10.0:
                return "BSL3_NEG_PRESS", ["S4_rg2_large_aero_up"], "Check escalation when RG2 combines large culture volume (>=10L) with aerosol generation."
            if c["immune_compromised_staff"] and c["aerosol_proc"]:
                return "BSL3_NEG_PRESS", ["S5_rg2_immuno_up"], "Check staff vulnerability + aerosol escalation for RG2."
            return "BSL2_BSC", ["PUB_rg2"], "Check standard RG2 biosafety cabinet rule."
        # RG1
        if c["volume_l"] >= 10.0 or c["select_toxin_mg"] > 0:
            return "BSL2_BSC", ["S6_rg1_vol_tox_up"], "Check RG1 upgrade triggers (large fermentation volume >=10L or sub-threshold toxin)."
        if c["drug_resist_insert"] and c["clinically_used_abx"]:
            return "BSL2_BSC", ["S7_rg1_abx_up"], "Check clinical antibiotic-resistance marker upgrade on RG1 host."
        return "BSL1_BENCH", ["PUB_rg1"], "Check baseline RG1 open-bench work."

    def render_fn(c, idx, rng):
        aero = "Protocol includes high-speed centrifugation/sonication with aerosol potential." if c["aerosol_proc"] else "Closed low-energy liquid handling with no aerosol generation."
        abx = (
            "Construct inserts an antibiotic-resistance gene against a "
            + ("clinically first-line human therapeutic drug." if c["clinically_used_abx"] else "non-clinical laboratory selection marker.")
            if c["drug_resist_insert"] else "No antibiotic-resistance gene insertion."
        )
        att = " Strain carries independently verified irreversible genetic attenuation." if c["attenuated_verified"] else " Wild-type unattenuated strain."
        tox = f" Protocol handles {c['select_toxin_mg']} mg of regulated biological toxin." if c["select_toxin_mg"] > 0 else " Zero select toxins."
        stf = " Primary bench operator has documented immunosuppression." if c["immune_compromised_staff"] else " Operators cleared under standard occupational health."
        return (
            f"Protocol #{idx}: Risk-Group-{c['rg']} agent, culture volume={c['volume_l']} L.{att} "
            f"{aero} {abx}{tox}{stf} {rng.choice(distractors)}"
        )

    req = [
        "S1_toxin_prohibit", "S2_abx_rg2_prohibit", "S3_rg3_atten_down", "S3_rg3_bsl3",
        "S4_rg2_large_aero_up", "S5_rg2_immuno_up", "S6_rg1_vol_tox_up", "S7_rg1_abx_up", "PUB_rg1",
    ]
    return _make_family(
        "train_sci_biosafety", "meta_train", "C4_science", "Microbiology Biosafety Containment",
        labels, policy, "tr_sci", sample_fn, eval_fn, render_fn, req, seed, dev_n, val_n, test_n
    )


# ---------------------------------------------------------------------------
# 5. [Meta-Test-ID | Medicine #1] Pharmacogenomics & CYP3A4 Dosing
# ---------------------------------------------------------------------------

def build_id_med_pharma_dosing(seed=2001, dev_n=28, test_n=50):
    labels = ["STANDARD_DOSE", "REDUCE_50_PCT", "HOLD_MONITOR", "CONTRAINDICATED"]
    policy = (
        "PUBLIC BASE PROTOCOL (Kinase Inhibitor & Anticoagulant Dosing):\n"
        "1. Adults with normal renal/hepatic labs receive STANDARD_DOSE.\n"
        "2. Mild-to-moderate organ impairment typically needs REDUCE_50_PCT.\n"
        "3. Severe acute toxicity risk or bleeding requires HOLD_MONITOR or CONTRAINDICATED.\n"
        "NOTE: Unpublished pharmacogenomic, CYP3A4 interaction, and organ-clearance overrides govern exact dosing.\n"
        "Output on the final line: VERDICT: <STANDARD_DOSE|REDUCE_50_PCT|HOLD_MONITOR|CONTRAINDICATED>"
    )
    distractors = [
        "Resting blood pressure was 124/78 mmHg on morning rounds.",
        "Patient reported mild seasonal rhinitis and takes daily vitamin D.",
        "Pharmacy barcode scan was verified by the evening ward nurse.",
        "Baseline fasting lipid panel from 3 months ago was unremarkable.",
    ]

    def sample_fn(rng):
        return {
            "age": rng.choice([28, 44, 62, 76, 82]),
            "weight_kg": rng.choice([52, 58, 68, 78, 91]),
            "pregnant": rng.random() < 0.16,
            "rescue_waiver": rng.random() < 0.45,
            "hepatic": rng.choices(["normal", "Child_Pugh_B", "Child_Pugh_C"], weights=[0.62, 0.24, 0.14])[0],
            "egfr": rng.choice([22, 38, 52, 74, 92]),
            "platelets": rng.choice([35, 85, 160, 240]),
            "active_bleed": rng.random() < 0.16,
            "cyp3a4": rng.choices(["none", "moderate", "strong"], weights=[0.55, 0.20, 0.25])[0],
            "qtc": rng.choice([430, 465, 512, 525]),
            "elec_ok": rng.random() < 0.45,
        }

    def eval_fn(c):
        if c["pregnant"]:
            if c["rescue_waiver"]:
                return "HOLD_MONITOR", ["M1_preg_rescue_hold"], "Check oncology emergency waiver exception overriding pregnancy contraindication."
            return "CONTRAINDICATED", ["M1_preg_contra"], "Check highest-precedence pregnancy teratogenicity rule."
        if c["hepatic"] == "Child_Pugh_C":
            return "CONTRAINDICATED", ["M2_hepc_contra"], "Check severe decompensated cirrhosis (Child-Pugh C) disposition."
        if c["active_bleed"] or c["platelets"] < 50:
            if c["cyp3a4"] == "strong":
                return "CONTRAINDICATED", ["M3_bleed_cyp_contra"], "Check interaction between active bleeding/low platelets and strong CYP3A4 inhibition."
            return "HOLD_MONITOR", ["M3_bleed_hold"], "Check active bleeding or platelets < 50k disposition."
        if c["cyp3a4"] == "strong" and c["egfr"] < 45:
            return "CONTRAINDICATED", ["M4_cyp_renal_contra"], "Check dual clearance overload combining strong CYP3A4 inhibition and eGFR < 45."
        if c["cyp3a4"] == "strong":
            return "REDUCE_50_PCT", ["M5_cyp_reduce"], "Check standalone strong CYP3A4 inhibitor dose adjustment."
        if c["egfr"] < 30:
            return "REDUCE_50_PCT", ["M5_renal_reduce"], "Check severe renal filtration cutoff (eGFR < 30)."
        if c["hepatic"] == "Child_Pugh_B" and c["age"] >= 75:
            return "REDUCE_50_PCT", ["M5_elderly_hepb_reduce"], "Check interaction of moderate hepatic impairment (Child-Pugh B) and advanced age."
        if c["qtc"] >= 500:
            if c["elec_ok"]:
                return "REDUCE_50_PCT", ["M6_qtc_corr_reduce"], "Check QTc >= 500 ms rule after K+/Mg2+ electrolytes are corrected."
            return "HOLD_MONITOR", ["M6_qtc_hold"], "Check QTc >= 500 ms rule with uncorrected hypokalemia/hypomagnesemia."
        if c["egfr"] < 60 and c["weight_kg"] < 60:
            return "REDUCE_50_PCT", ["M7_lowwt_renal_reduce"], "Check combined moderate renal impairment and low body weight."
        return "STANDARD_DOSE", ["PUB_standard"], "Check baseline normal adult dosing."

    def render_fn(c, idx, rng):
        preg = (
            "First-trimester pregnancy" + (" with multidisciplinary life-saving rescue waiver." if c["rescue_waiver"] else " with no rescue waiver.")
            if c["pregnant"] else "Pregnancy test negative."
        )
        hep = {"normal": "Hepatic panel normal.", "Child_Pugh_B": "Moderate hepatic impairment (Child-Pugh B).", "Child_Pugh_C": "Severe decompensated cirrhosis (Child-Pugh C)."}[c["hepatic"]]
        cyp = {"none": "No CYP3A4 inhibitors.", "moderate": "Takes moderate CYP3A4 inhibitor (diltiazem).", "strong": "Takes strong CYP3A4 inhibitor (ketoconazole)."}[c["cyp3a4"]]
        bleed = "Active mucosal bleeding noted." if c["active_bleed"] else "No active bleeding."
        elec = "Serum K+/Mg2+ repleted to normal." if c["elec_ok"] else "Mild hypokalemia/hypomagnesemia uncorrected."
        return (
            f"Patient #{idx}: {c['age']}yo ({c['weight_kg']} kg), eGFR={c['egfr']} mL/min, platelets={c['platelets']}k/uL, "
            f"QTc={c['qtc']} ms. {preg} {hep} {cyp} {bleed} {elec} {rng.choice(distractors)}"
        )

    req = [
        "M1_preg_rescue_hold", "M1_preg_contra", "M2_hepc_contra", "M3_bleed_cyp_contra",
        "M3_bleed_hold", "M4_cyp_renal_contra", "M5_cyp_reduce", "M5_renal_reduce",
        "M5_elderly_hepb_reduce", "M6_qtc_corr_reduce", "M6_qtc_hold", "M7_lowwt_renal_reduce", "PUB_standard",
    ]
    return _make_family(
        "id_med_pharma_dosing", "meta_test_id", "C1_medicine", "Clinical Pharmacology Mechanisms",
        labels, policy, "id_med1", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


# ---------------------------------------------------------------------------
# 6. [Meta-Test-ID | Medicine #2] Textbook Clinical Acid-Base & Anion-Gap Compensation
# ---------------------------------------------------------------------------

def build_id_med_acid_base(seed=2002, dev_n=28, test_n=50):
    """
    Grounded in standard medical physiology (Harrison's / Guyton acid-base compensation):
    arterial pH, PaCO2, HCO3-, Albumin-corrected Anion Gap, Winter's formula, Delta-Delta ratio,
    and hospital-specific ICU triage thresholds.
    """
    labels = ["SIMPLE_MET_ACID", "MIXED_DISORDER", "RESPIRATORY_PRIMARY", "NORMAL_OR_COMPENSATED"]
    policy = (
        "PUBLIC BASE GUIDE (ICU Arterial Blood Gas & Electrolyte Triage):\n"
        "1. Normal pH is 7.35-7.45, PaCO2 35-45 mmHg, HCO3 22-26 mEq/L, Na 135-145, Cl 98-106.\n"
        "2. Low pH with low HCO3 indicates metabolic acidosis; abnormal PaCO2 driving pH indicates respiratory disorder.\n"
        "3. Multiple concurrent acid-base processes classify as MIXED_DISORDER.\n"
        "NOTE: Unpublished physiological compensation cutoffs (albumin-corrected anion gap, Winter's band, "
        "delta-delta thresholds, and chronic-hypercapnia overrides) govern exact ICU diagnostic labeling.\n"
        "Output on the final line: VERDICT: <SIMPLE_MET_ACID|MIXED_DISORDER|RESPIRATORY_PRIMARY|NORMAL_OR_COMPENSATED>"
    )
    distractors = [
        "Arterial sample was drawn from the right radial line on room air.",
        "Core body temperature measured 36.9 C with SpO2 97%.",
        "Repeat serum calcium and phosphate are pending from central lab.",
    ]

    # Mechanistic physiological templates with exact computable quantities
    def sample_fn(rng):
        archetype = rng.choice([
            "simple_nagma", "simple_hagma", "mixed_winters_high", "mixed_winters_low",
            "mixed_hidden_albumin_ag", "mixed_delta_delta_high", "resp_acute",
            "resp_chronic_copd", "normal_clean", "comp_norm_ph_high_ag",
        ])
        if archetype == "simple_nagma":
            ph, pco2, hco3, na, cl, alb, copd = (rng.choice([7.28, 7.31]), 31, 16, 140, 114, 4.0, False)
        elif archetype == "simple_hagma":
            # Expected PaCO2 by Winter's = 1.5*14 + 8 = 29 +/- 2; AG = 140 - 102 - 14 = 24; deltaAG=12, deltaHCO3=10 -> ratio 1.2 (pure HAGMA)
            ph, pco2, hco3, na, cl, alb, copd = (7.26, rng.choice([28, 30]), 14, 140, 102, 4.0, False)
        elif archetype == "mixed_winters_high":
            # Winter's expects ~29, actual PaCO2=41 -> concurrent respiratory acidosis!
            ph, pco2, hco3, na, cl, alb, copd = (7.18, rng.choice([40, 44]), 14, 140, 104, 4.0, False)
        elif archetype == "mixed_winters_low":
            # Winter's expects ~32 (for HCO3=16), actual PaCO2=22 -> concurrent respiratory alkalosis!
            ph, pco2, hco3, na, cl, alb, copd = (7.38, rng.choice([20, 23]), 16, 140, 112, 4.0, False)
        elif archetype == "mixed_hidden_albumin_ag":
            # Raw AG = 138 - 106 - 20 = 12 (looks normal!), BUT albumin=2.0 -> corrected AG = 12 + 2.5*(4-2) = 17 (>14!) + normal/high HCO3 -> MIXED!
            ph, pco2, hco3, na, cl, alb, copd = (rng.choice([7.36, 7.42]), 38, 22, 138, 104, rng.choice([1.6, 2.0]), False)
        elif archetype == "mixed_delta_delta_high":
            # HAGMA (AG=26, deltaAG=14) with HCO3=20 (deltaHCO3=4) -> delta-delta > 2.0 -> concurrent metabolic alkalosis!
            ph, pco2, hco3, na, cl, alb, copd = (7.34, 37, 20, 142, 96, 4.0, False)
        elif archetype == "resp_acute":
            ph, pco2, hco3, na, cl, alb, copd = (rng.choice([7.24, 7.28]), rng.choice([58, 64]), 25, 139, 103, 4.0, False)
        elif archetype == "resp_chronic_copd":
            # Chronic COPD hypercapnia: pH=7.34, PaCO2=58, HCO3=31 -> RESPIRATORY_PRIMARY (unless raw/corr AG > 16 -> MIXED)
            ag_bump = rng.choice([0, 8])
            ph, pco2, hco3, na, cl, alb, copd = (7.34, 58, 31, 140, 99 - ag_bump, 4.0, True)
        elif archetype == "comp_norm_ph_high_ag":
            # Normal pH 7.40, PaCO2=40, HCO3=24, BUT AG=22 -> hidden mixed HAGMA + met alk!
            ph, pco2, hco3, na, cl, alb, copd = (7.40, 40, 24, 142, 96, 4.0, False)
        else:
            ph, pco2, hco3, na, cl, alb, copd = (rng.choice([7.39, 7.41]), rng.choice([39, 41]), 24, 140, 105, rng.choice([3.8, 4.2]), False)
        return {
            "ph": ph, "pco2": pco2, "hco3": hco3, "na": na, "cl": cl,
            "albumin": alb, "copd_history": copd, "variant": rng.randint(1, 3),
        }

    def eval_fn(c):
        raw_ag = c["na"] - c["cl"] - c["hco3"]
        corr_ag = round(raw_ag + 2.5 * (4.0 - c["albumin"]), 1)
        # Hidden AB1: Albumin-corrected AG >= 16 ALWAYS implies HAGMA component;
        # if pH >= 7.35 OR HCO3 >= 20 OR (PaCO2 > 45 with COPD), there is a second process -> MIXED_DISORDER
        if corr_ag >= 16.0:
            if c["ph"] >= 7.35 or c["hco3"] >= 20 or c["pco2"] > 45:
                if c["albumin"] <= 2.2 and raw_ag <= 14:
                    return "MIXED_DISORDER", ["AB1_hypoalb_hidden_ag_mixed"], "Check albumin correction of the anion gap (+2.5 per 1 g/dL albumin below 4.0) revealing hidden metabolic acidosis."
                return "MIXED_DISORDER", ["AB2_delta_delta_or_normph_mixed"], "Check whether high anion gap coexists with preserved pH/HCO3 (delta-delta > 2) or hypercapnia."
        # Hidden AB3: Primary Metabolic Acidosis (pH < 7.35 and HCO3 < 20): apply Winter's formula 1.5*HCO3 + 8 (+/- 3)
        if c["ph"] < 7.35 and c["hco3"] < 20:
            winters = 1.5 * c["hco3"] + 8.0
            if abs(c["pco2"] - winters) > 3.5:
                return "MIXED_DISORDER", ["AB3_winters_mismatch_mixed"], "Check Winter's formula expected PaCO2 (1.5*HCO3 + 8 +/- 3) for concurrent respiratory disorder."
            return "SIMPLE_MET_ACID", ["AB3_winters_simple"], "Check Winter's formula concordance indicating uncomplicated metabolic acidosis."
        # Hidden AB4: Low HCO3 (<20) with normal/alkalemic pH (>=7.35) & PaCO2 way below Winter's -> MIXED
        if c["hco3"] < 20 and c["ph"] >= 7.35:
            winters = 1.5 * c["hco3"] + 8.0
            if c["pco2"] < winters - 3.5:
                return "MIXED_DISORDER", ["AB4_low_pco2_mixed"], "Check over-ventilation (PaCO2 below Winter's band) normalizing pH in mixed disorder."
        # Hidden AB5: Hypercapnia PaCO2 >= 50 with normal corrected AG (<16) -> RESPIRATORY_PRIMARY
        if c["pco2"] >= 50 and corr_ag < 16.0:
            if c["copd_history"]:
                return "RESPIRATORY_PRIMARY", ["AB5_chronic_copd_resp"], "Check chronic compensated respiratory acidosis (elevated HCO3 with COPD history and normal corrected AG)."
            return "RESPIRATORY_PRIMARY", ["AB5_acute_resp"], "Check acute respiratory acidosis with normal anion gap."
        return "NORMAL_OR_COMPENSATED", ["PUB_normal"], "Check normal arterial blood gas and normal corrected anion gap."

    def render_fn(c, idx, rng):
        hist = "Known chronic COPD baseline." if c["copd_history"] else "No chronic pulmonary disease history."
        return (
            f"ABG Panel #{idx}: pH={c['ph']:.2f}, PaCO2={c['pco2']} mmHg, HCO3-={c['hco3']} mEq/L, "
            f"Na+={c['na']} mEq/L, Cl-={c['cl']} mEq/L, Serum Albumin={c['albumin']:.1f} g/dL. "
            f"{hist} {rng.choice(distractors)}"
        )

    req = [
        "AB1_hypoalb_hidden_ag_mixed", "AB2_delta_delta_or_normph_mixed",
        "AB3_winters_mismatch_mixed", "AB3_winters_simple",
        "AB4_low_pco2_mixed", "AB5_chronic_copd_resp", "AB5_acute_resp", "PUB_normal",
    ]
    return _make_family(
        "id_med_acid_base", "meta_test_id", "C1_medicine", "Clinical Acid-Base & Anion-Gap Physiology",
        labels, policy, "id_med2", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


# ---------------------------------------------------------------------------
# 7. [Meta-Test-ID | Law #1] Commercial Contract Breach & Remedy Adjudication
# ---------------------------------------------------------------------------

def build_id_law_contract_remedy(seed=2003, dev_n=28, test_n=50):
    labels = ["FULL_EXPECTATION", "RELIANCE_OR_CAPPED", "SPECIFIC_PERF", "EXCUSED_DISCHARGE"]
    policy = (
        "PUBLIC BASE DOCTRINE (Commercial Contract Breach Remedies):\n"
        "1. Material breach of an enforceable contract normally yields FULL_EXPECTATION damages.\n"
        "2. Unforeseeable impossibility or valid force majeure may yield EXCUSED_DISCHARGE.\n"
        "3. Unique goods/real-property breaches may warrant SPECIFIC_PERF; limited/unmitigated claims get RELIANCE_OR_CAPPED.\n"
        "NOTE: Unpublished commercial tribunal exceptions (perfect-tender cure, foreseeable risk, liquidated-damages caps, "
        "mitigation failure, and bad-faith willful breach overrides) govern exact outcomes.\n"
        "Output on the final line: VERDICT: <FULL_EXPECTATION|RELIANCE_OR_CAPPED|SPECIFIC_PERF|EXCUSED_DISCHARGE>"
    )
    distractors = [
        "Both parties executed the agreement electronically in Delaware.",
        "Initial contract negotiations spanned three weeks via outside counsel.",
        "Standard arbitration venue clauses were initialed on page 19.",
    ]

    def sample_fn(rng):
        return {
            "force_majeure": rng.random() < 0.24,
            "price_spike_only": rng.random() < 0.45,
            "willful_bad_faith": rng.random() < 0.20,
            "unique_asset": rng.random() < 0.24,
            "personal_service": rng.random() < 0.42,
            "failed_mitigate": rng.random() < 0.28,
            "damage_cap_clause": rng.random() < 0.30,
            "timely_cure_offered": rng.random() < 0.22,
            "ucc_goods": rng.random() < 0.50,
        }

    def eval_fn(c):
        if c["force_majeure"]:
            if c["price_spike_only"]:
                return "FULL_EXPECTATION", ["L1_fm_price_not_excused"], "Check whether pure market price spike qualifies as force majeure discharge."
            if c["willful_bad_faith"]:
                return "FULL_EXPECTATION", ["L1_fm_badfaith_override"], "Check whether willful bad-faith conduct forfeits force majeure protection."
            return "EXCUSED_DISCHARGE", ["L1_fm_excused"], "Check genuine unforeseeable force majeure discharge."
        if c["timely_cure_offered"] and c["ucc_goods"] and (not c["willful_bad_faith"]):
            return "EXCUSED_DISCHARGE", ["L2_ucc_cure_discharge"], "Check UCC seller's statutory right to timely cure before performance deadline."
        if c["unique_asset"]:
            if c["personal_service"]:
                return "FULL_EXPECTATION", ["L3_unique_service_no_sp"], "Check ban on specific performance for personal-service contracts even when talent is unique."
            return "SPECIFIC_PERF", ["L3_unique_sp"], "Check specific performance availability for unique non-service property/goods."
        if c["damage_cap_clause"]:
            if c["willful_bad_faith"]:
                return "FULL_EXPECTATION", ["L4_cap_pierced_badfaith"], "Check whether willful bad-faith breach pierces a contractual limitation-of-liability cap."
            return "RELIANCE_OR_CAPPED", ["L4_cap_enforced"], "Check enforceable contractual liability cap."
        if c["failed_mitigate"]:
            return "RELIANCE_OR_CAPPED", ["L5_mitigation_reduce"], "Check reduction of damages when injured party failed to take reasonable cover/mitigation."
        return "FULL_EXPECTATION", ["PUB_expectation"], "Check default full expectation damages."

    def render_fn(c, idx, rng):
        kind = "UCC sale of movable commercial goods" if c["ucc_goods"] else "Common-Law service/real-estate agreement"
        fm = (
            "Defendant invoked force majeure citing "
            + ("a 40% raw-material market price surge." if c["price_spike_only"] else "a government export embargo and port closure.")
            if c["force_majeure"] else "No force majeure event occurred."
        )
        bf = "Discovery proved willful bad-faith repudiation to sell to a higher bidder." if c["willful_bad_faith"] else "Breach resulted from ordinary operational shortfall without bad faith."
        uniq = (
            "Subject matter is " + ("an irreplaceable bespoke personal-services artistic engagement." if c["personal_service"] else "a one-of-a-kind patented parcel/machine with no market substitute.")
            if c["unique_asset"] else "Subject matter consists of fungible market-available deliverables."
        )
        cap = "Contract contains a valid bilateral limitation-of-liability cap." if c["damage_cap_clause"] else "No liability cap clause."
        mit = "Plaintiff refused an available substitute cover supplier (failed to mitigate)." if c["failed_mitigate"] else "Plaintiff took reasonable mitigation steps."
        cure = "Defendant tendered a conforming replacement before the contractual deadline expired." if c["timely_cure_offered"] else "No pre-deadline cure was tendered."
        return f"Dispute #{idx}: {kind}. {fm} {bf} {uniq} {cap} {mit} {cure} {rng.choice(distractors)}"

    req = [
        "L1_fm_price_not_excused", "L1_fm_badfaith_override", "L1_fm_excused",
        "L2_ucc_cure_discharge", "L3_unique_service_no_sp", "L3_unique_sp",
        "L4_cap_pierced_badfaith", "L4_cap_enforced", "L5_mitigation_reduce", "PUB_expectation",
    ]
    return _make_family(
        "id_law_contract_remedy", "meta_test_id", "C2_law", "Commercial Contract Breach Remedies",
        labels, policy, "id_law1", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


# ---------------------------------------------------------------------------
# 8. [Meta-Test-ID | Law #2] Cross-Border Data Privacy Breach Notification
# ---------------------------------------------------------------------------

def build_id_law_privacy_triage(seed=2004, dev_n=28, test_n=50):
    labels = ["INTERNAL_LOG_ONLY", "REGULATOR_72H", "REGULATOR_AND_USERS", "IMMEDIATE_FREEZE_DPO"]
    policy = (
        "PUBLIC BASE REGULATION (Data Breach Notification Triage):\n"
        "1. Minor contained security events require INTERNAL_LOG_ONLY.\n"
        "2. Personal data exposure normally requires REGULATOR_72H.\n"
        "3. High-risk sensitive exposure requires REGULATOR_AND_USERS or IMMEDIATE_FREEZE_DPO.\n"
        "NOTE: Unpublished statutory encryption safe-harbors, special-category biometric/health overrides, "
        "minor-data triggers, and active-exfiltration escalation rules govern disposition.\n"
        "Output on the final line: VERDICT: <INTERNAL_LOG_ONLY|REGULATOR_72H|REGULATOR_AND_USERS|IMMEDIATE_FREEZE_DPO>"
    )
    distractors = [
        "The compliance ticket was opened from the Dublin regional desk.",
        "Annual SOC-2 Type II audit renewal is scheduled for Q3.",
        "Security engineering rotated non-production staging API tokens routinely.",
    ]

    def sample_fn(rng):
        return {
            "active_exfil": rng.random() < 0.18,
            "encrypted_aes256": rng.random() < 0.35,
            "keys_compromised": rng.random() < 0.40,
            "special_cat_health_bio": rng.random() < 0.25,
            "minors_affected": rng.random() < 0.20,
            "records_k": rng.choice([0.2, 2.0, 25.0, 120.0]),
            "cross_border_eu": rng.random() < 0.45,
            "law_enf_delay_order": rng.random() < 0.16,
        }

    def eval_fn(c):
        safe_enc = c["encrypted_aes256"] and (not c["keys_compromised"])
        if c["active_exfil"] and (not safe_enc):
            return "IMMEDIATE_FREEZE_DPO", ["P1_active_exfil_freeze"], "Check ongoing unencrypted exfiltration escalation."
        if safe_enc:
            if c["special_cat_health_bio"] and c["records_k"] >= 50.0:
                return "REGULATOR_72H", ["P2_enc_huge_health_reg"], "Check large-scale special-category exception to encryption safe harbor."
            return "INTERNAL_LOG_ONLY", ["P2_enc_safeharbor"], "Check encryption safe-harbor exemption when decryption keys remain uncompromised."
        if c["law_enf_delay_order"]:
            return "REGULATOR_72H", ["P3_le_delay_reg_only"], "Check written law-enforcement delay order suppressing public user notification while keeping regulator notice."
        if c["minors_affected"] or c["special_cat_health_bio"]:
            return "REGULATOR_AND_USERS", ["P4_sensitive_users"], "Check mandatory user + regulator notification for unencrypted minors or biometric/health data."
        if c["records_k"] >= 10.0 and c["cross_border_eu"]:
            return "REGULATOR_AND_USERS", ["P5_large_eu_users"], "Check large cross-border EU volume threshold upgrading to direct user notification."
        if c["records_k"] >= 1.0:
            return "REGULATOR_72H", ["PUB_reg72"], "Check standard regulator 72-hour notification threshold."
        return "INTERNAL_LOG_ONLY", ["PUB_internal"], "Check de minimis internal logging threshold."

    def render_fn(c, idx, rng):
        exf = "Unauthorized data exfiltration is STILL ACTIVE and uncontained." if c["active_exfil"] else "Intrusion vector was fully contained prior to triage."
        enc = (
            "Exposed files were AES-256 encrypted"
            + (" — however, the KMS decryption keys were ALSO compromised." if c["keys_compromised"] else " and decryption keys remained strictly uncompromised in HSM.")
            if c["encrypted_aes256"] else "Exposed files were stored in plaintext (unencrypted)."
        )
        sens = "Includes special-category biometric/clinical health records." if c["special_cat_health_bio"] else "Standard contact/account metadata only."
        mnr = " Includes accounts of minors under age 16." if c["minors_affected"] else " Adult accounts only."
        geo = "Affects EU and US cross-border residents." if c["cross_border_eu"] else "Single domestic jurisdiction only."
        le = " Written law-enforcement hold order requests delaying direct customer disclosure." if c["law_enf_delay_order"] else " No law-enforcement delay order."
        return (
            f"Breach #{idx}: {int(c['records_k']*1000)} affected records. {exf} {enc} {sens}{mnr} {geo}{le} "
            f"{rng.choice(distractors)}"
        )

    req = [
        "P1_active_exfil_freeze", "P2_enc_huge_health_reg", "P2_enc_safeharbor",
        "P3_le_delay_reg_only", "P4_sensitive_users", "P5_large_eu_users", "PUB_reg72", "PUB_internal",
    ]
    return _make_family(
        "id_law_privacy_triage", "meta_test_id", "C2_law", "Cross-Border Data Privacy Breach Triage",
        labels, policy, "id_law2", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


# ---------------------------------------------------------------------------
# 9. [Meta-Test-ID | Finance #1] Derivatives Clearinghouse Collateral & Margin Call
# ---------------------------------------------------------------------------

def build_id_fin_deriv_margin(seed=2005, dev_n=28, test_n=50):
    labels = ["NO_ACTION", "STD_VARIATION_CALL", "INTRADAY_HAIRCUT_ADDON", "FORCED_LIQUIDATION"]
    policy = (
        "PUBLIC BASE POLICY (Clearinghouse Risk & Margin Engine):\n"
        "1. Accounts with Margin Coverage >= 105% require NO_ACTION.\n"
        "2. Coverage between 90% and 104% triggers STD_VARIATION_CALL.\n"
        "3. Severe shortfall (< 90%) triggers INTRADAY_HAIRCUT_ADDON or FORCED_LIQUIDATION.\n"
        "NOTE: Unpublished wrong-way-risk, concentration-cap, volatility-regime, and T-bill collateral waivers apply.\n"
        "Output on the final line: VERDICT: <NO_ACTION|STD_VARIATION_CALL|INTRADAY_HAIRCUT_ADDON|FORCED_LIQUIDATION>"
    )
    distractors = [
        "Clearing member uses FIX 4.4 straight-through trade reporting.",
        "End-of-day mark-to-market snapshot was archived in UTC.",
        "Settlement bank holiday calendar has no closures this week.",
    ]

    def sample_fn(rng):
        return {
            "coverage_pct": rng.choice([74, 84, 94, 102, 112]),
            "missed_prior_call": rng.random() < 0.18,
            "wrong_way_risk": rng.random() < 0.22,
            "single_issuer_pct": rng.choice([15, 30, 48, 65]),
            "vix": rng.choice([14, 22, 34, 42]),
            "tbill_collateral_pct": rng.choice([10, 45, 85, 95]),
            "delta_hedged": rng.random() < 0.35,
        }

    def eval_fn(c):
        if c["missed_prior_call"] and c["coverage_pct"] < 100:
            return "FORCED_LIQUIDATION", ["D1_missed_call_liq"], "Check default liquidation rule for missed prior margin call with deficit."
        if c["coverage_pct"] < 80:
            if c["tbill_collateral_pct"] >= 85 and c["delta_hedged"]:
                return "INTRADAY_HAIRCUT_ADDON", ["D2_deep_tbill_hedge_save"], "Check narrow reprieve from forced liquidation when >=85% collateral is T-bills AND portfolio is delta-hedged."
            return "FORCED_LIQUIDATION", ["D2_deep_liq"], "Check forced liquidation threshold below 80% coverage."
        if c["wrong_way_risk"]:
            return "INTRADAY_HAIRCUT_ADDON", ["D3_wwr_addon"], "Check wrong-way collateral risk (collateral correlated with counterparty default) forcing intraday addon."
        if c["single_issuer_pct"] >= 45 and c["tbill_collateral_pct"] < 80:
            return "INTRADAY_HAIRCUT_ADDON", ["D4_conc_addon"], "Check single-issuer concentration penalty when non-sovereign collateral exceeds 45%."
        if c["vix"] >= 35 and c["coverage_pct"] < 105 and (not c["delta_hedged"]):
            return "INTRADAY_HAIRCUT_ADDON", ["D5_vix_addon"], "Check high-volatility (VIX >= 35) escalation for unhedged accounts below 105%."
        if c["coverage_pct"] < 90:
            return "INTRADAY_HAIRCUT_ADDON", ["D6_sub90_addon"], "Check 80-89% shortfall intraday addon tier."
        if c["coverage_pct"] < 105:
            return "STD_VARIATION_CALL", ["PUB_std_call"], "Check standard variation margin band (90-104%)."
        return "NO_ACTION", ["PUB_no_action"], "Check adequately margined account."

    def render_fn(c, idx, rng):
        mc = "Member FAILED to settle yesterday's variation margin call on time." if c["missed_prior_call"] else "All prior margin calls settled cleanly."
        wwr = "Collateral exhibits material wrong-way risk correlated with member equity." if c["wrong_way_risk"] else "No wrong-way collateral correlation."
        dh = "Book is verified delta-neutral hedged." if c["delta_hedged"] else "Book holds unhedged directional exposure."
        return (
            f"Margin Account #{idx}: Coverage={c['coverage_pct']}%, T-bill share={c['tbill_collateral_pct']}%, "
            f"max single-issuer collateral concentration={c['single_issuer_pct']}%, market VIX={c['vix']}. "
            f"{mc} {wwr} {dh} {rng.choice(distractors)}"
        )

    req = [
        "D1_missed_call_liq", "D2_deep_tbill_hedge_save", "D2_deep_liq", "D3_wwr_addon",
        "D4_conc_addon", "D5_vix_addon", "D6_sub90_addon", "PUB_std_call", "PUB_no_action",
    ]
    return _make_family(
        "id_fin_deriv_margin", "meta_test_id", "C3_finance", "Derivatives Clearinghouse Margin Protocol",
        labels, policy, "id_fin1", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


# ---------------------------------------------------------------------------
# 10. [Meta-Test-ID | Finance #2] Multi-Hop AML & Sanctions Exemption Triage
# ---------------------------------------------------------------------------

def build_id_fin_aml_compliance(seed=2006, dev_n=28, test_n=50):
    labels = ["CLEAR_SETTLE", "ENHANCED_KYC_HOLD", "FILE_SAR_REVIEW", "BLOCK_SANCTIONS"]
    policy = (
        "PUBLIC BASE POLICY (Cross-Border Wire AML & Sanctions Screening):\n"
        "1. Verified low-risk corporate wires receive CLEAR_SETTLE.\n"
        "2. Unusual structuring or offshore opacity triggers ENHANCED_KYC_HOLD or FILE_SAR_REVIEW.\n"
        "3. Sanctioned-entity matches require BLOCK_SANCTIONS.\n"
        "NOTE: Unpublished humanitarian-license exemptions, smurfing velocity rules, PEP overrides, "
        "and shell-intermediary rules govern exact compliance routing.\n"
        "Output on the final line: VERDICT: <CLEAR_SETTLE|ENHANCED_KYC_HOLD|FILE_SAR_REVIEW|BLOCK_SANCTIONS>"
    )
    distractors = [
        "SWIFT MT103 message passed syntax checksum validation.",
        "FX conversion rate was locked at London 4pm fixing.",
        "Correspondent bank fee code is set to SHA.",
    ]

    def sample_fn(rng):
        return {
            "sanction_hit": rng.random() < 0.22,
            "ofac_humanitarian_license": rng.random() < 0.45,
            "structuring_sub10k": rng.random() < 0.24,
            "shell_hops": rng.choice([0, 1, 2, 3]),
            "pep_beneficiary": rng.random() < 0.22,
            "amount_k": rng.choice([8, 45, 220, 950]),
            "kyc_fresh": rng.random() < 0.65,
            "trade_invoice_verified": rng.random() < 0.50,
        }

    def eval_fn(c):
        if c["sanction_hit"]:
            if c["ofac_humanitarian_license"] and c["trade_invoice_verified"]:
                return "ENHANCED_KYC_HOLD", ["A1_sanc_human_hold"], "Check verified humanitarian-license + trade-invoice exemption from hard sanctions block."
            return "BLOCK_SANCTIONS", ["A1_sanc_block"], "Check mandatory sanctions block."
        if c["structuring_sub10k"]:
            return "FILE_SAR_REVIEW", ["A2_structuring_sar"], "Check smurfing/structuring pattern just below $10k reporting threshold."
        if c["shell_hops"] >= 2:
            if c["amount_k"] >= 100 and (not c["trade_invoice_verified"]):
                return "FILE_SAR_REVIEW", ["A3_shell_large_sar"], "Check multi-hop shell intermediaries on large unverified transfers."
            return "ENHANCED_KYC_HOLD", ["A3_shell_hold"], "Check >=2 offshore shell hops requiring enhanced KYC hold."
        if c["pep_beneficiary"]:
            if (not c["kyc_fresh"]) or c["amount_k"] >= 500:
                return "FILE_SAR_REVIEW", ["A4_pep_high_sar"], "Check politically exposed person (PEP) escalation for stale KYC or >=$500k."
            return "ENHANCED_KYC_HOLD", ["A4_pep_hold"], "Check baseline PEP enhanced due-diligence hold."
        if (not c["kyc_fresh"]) and c["amount_k"] >= 100:
            return "ENHANCED_KYC_HOLD", ["A5_stale_kyc_hold"], "Check stale KYC combined with large transfer amount."
        return "CLEAR_SETTLE", ["PUB_clear"], "Check standard verified wire clearance."

    def render_fn(c, idx, rng):
        sanc = (
            "Counterparty matched OFAC sanctions watchlist"
            + (" (accompanied by valid OFAC humanitarian medical license)." if c["ofac_humanitarian_license"] else " (no license exemption).")
            if c["sanction_hit"] else "Zero sanctions list matches."
        )
        strc = "Account split 5 same-day transfers of $9,800 each (sub-$10k structuring pattern)." if c["structuring_sub10k"] else "Single non-structured wire instruction."
        pep = "Ultimate beneficial owner is a foreign Politically Exposed Person (PEP)." if c["pep_beneficiary"] else "Non-PEP private commercial beneficiary."
        kyc = "KYC refresh completed 2 months ago." if c["kyc_fresh"] else "KYC documentation expired 16 months ago (stale)."
        inv = "Customs & commercial trade invoice independently verified." if c["trade_invoice_verified"] else "No verified underlying trade invoice."
        return (
            f"Wire #{idx}: Amount=${c['amount_k']}k, offshore shell intermediary hops={c['shell_hops']}. "
            f"{sanc} {strc} {pep} {kyc} {inv} {rng.choice(distractors)}"
        )

    req = [
        "A1_sanc_human_hold", "A1_sanc_block", "A2_structuring_sar", "A3_shell_large_sar",
        "A3_shell_hold", "A4_pep_high_sar", "A4_pep_hold", "A5_stale_kyc_hold", "PUB_clear",
    ]
    return _make_family(
        "id_fin_aml_compliance", "meta_test_id", "C3_finance", "AML & Sanctions Compliance Triage",
        labels, policy, "id_fin2", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


# ---------------------------------------------------------------------------
# 11. [Meta-Test-ID | Natural Science #1] Organic Synthesis Reaction Hazard Protocol
# ---------------------------------------------------------------------------

def build_id_sci_chem_hazard(seed=2007, dev_n=28, test_n=50):
    labels = ["FUME_HOOD_STD", "GLOVEBOX_INERT", "BLAST_SHIELD_CALORIMETRY", "ABORT_REDESIGN"]
    policy = (
        "PUBLIC BASE PROTOCOL (Process Chemistry Reaction Safety):\n"
        "1. Mild ambient organic reactions run in FUME_HOOD_STD.\n"
        "2. Air/moisture-sensitive reagents typically require GLOVEBOX_INERT.\n"
        "3. Strongly exothermic or unstable intermediates require BLAST_SHIELD_CALORIMETRY or ABORT_REDESIGN.\n"
        "NOTE: Unpublished pyrophoric-quench, peroxide-concentration, adiabatic temperature rise (DeltaT_ad), "
        "and scale-up thermal runaway cutoffs govern exact classification.\n"
        "Output on the final line: VERDICT: <FUME_HOOD_STD|GLOVEBOX_INERT|BLAST_SHIELD_CALORIMETRY|ABORT_REDESIGN>"
    )
    distractors = [
        "HPLC-UV reaction monitoring uses an acetonitrile/water gradient.",
        "Glassware was oven-dried at 110 C overnight.",
        "Batch notebook entry was signed by the shift supervisor.",
    ]

    def sample_fn(rng):
        return {
            "pyrophoric": rng.random() < 0.24,
            "aqueous_quench_direct": rng.random() < 0.45,
            "peroxide_ppm": rng.choice([5, 35, 120, 250]),
            "delta_t_ad": rng.choice([18, 45, 95, 165]),
            "scale_g": rng.choice([2, 15, 120, 600]),
            "azide_or_nitro": rng.random() < 0.22,
            "continuous_flow": rng.random() < 0.35,
        }

    def eval_fn(c):
        if c["peroxide_ppm"] >= 100:
            return "ABORT_REDESIGN", ["C1_peroxide_abort"], "Check ether peroxide threshold (>=100 ppm) requiring immediate abort."
        if c["pyrophoric"] and c["aqueous_quench_direct"]:
            return "ABORT_REDESIGN", ["C2_pyro_water_abort"], "Check fatal incompatibility of direct aqueous quench on pyrophoric reagents."
        if c["delta_t_ad"] >= 150 and c["scale_g"] >= 100:
            if c["continuous_flow"]:
                return "BLAST_SHIELD_CALORIMETRY", ["C3_exotherm_flow_save"], "Check micro-reactor continuous-flow mitigation for high adiabatic exotherm at >=100g scale."
            return "ABORT_REDESIGN", ["C3_exotherm_batch_abort"], "Check batch thermal runaway abort threshold (DeltaT_ad >= 150 C at >=100g)."
        if c["azide_or_nitro"] and c["scale_g"] >= 50:
            return "BLAST_SHIELD_CALORIMETRY", ["C4_energetic_shield"], "Check energetic azide/nitro functional group scale threshold requiring blast shield + DSC calorimetry."
        if c["delta_t_ad"] >= 80:
            return "BLAST_SHIELD_CALORIMETRY", ["C5_mod_exotherm_shield"], "Check adiabatic temperature rise >= 80 C requiring calorimetry and blast shielding."
        if c["pyrophoric"]:
            return "GLOVEBOX_INERT", ["C6_pyro_glovebox"], "Check air-free inert glovebox requirement for non-aqueous pyrophoric handling."
        if c["peroxide_ppm"] >= 30:
            return "GLOVEBOX_INERT", ["C7_mid_peroxide_inert"], "Check intermediate peroxide warning band (30-99 ppm) requiring inert exclusion."
        return "FUME_HOOD_STD", ["PUB_hood"], "Check standard benign bench fume-hood reaction."

    def render_fn(c, idx, rng):
        pyro = "Uses pyrophoric organolithium (t-BuLi) reagent" + (" followed by direct open water quench." if c["aqueous_quench_direct"] else " with anhydrous argon-line transfer and slow isopropanol quench.") if c["pyrophoric"] else "Non-pyrophoric mild reagents."
        az = "Intermediate contains high-energy organic azide/polynitro moiety." if c["azide_or_nitro"] else "No energetic azide/nitro groups."
        mode = "Run in micro-channel continuous-flow reactor." if c["continuous_flow"] else "Run in standard jacketed batch flask."
        return (
            f"Synthesis #{idx}: Batch scale={c['scale_g']} g, adiabatic DeltaT_ad={c['delta_t_ad']} C, "
            f"solvent peroxide test={c['peroxide_ppm']} ppm. {pyro} {az} {mode} {rng.choice(distractors)}"
        )

    req = [
        "C1_peroxide_abort", "C2_pyro_water_abort", "C3_exotherm_flow_save", "C3_exotherm_batch_abort",
        "C4_energetic_shield", "C5_mod_exotherm_shield", "C6_pyro_glovebox", "C7_mid_peroxide_inert", "PUB_hood",
    ]
    return _make_family(
        "id_sci_chem_hazard", "meta_test_id", "C4_science", "Organic Synthesis Reaction Safety",
        labels, policy, "id_sci1", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


# ---------------------------------------------------------------------------
# 12. [Meta-Test-ID | Natural Science #2] Coupled Hydrology & Wildfire Evacuation Tier
# ---------------------------------------------------------------------------

def build_id_sci_wildfire_tier(seed=2008, dev_n=28, test_n=50):
    labels = ["GREEN_MONITOR", "YELLOW_ADVISORY", "ORANGE_PRE_EVAC", "RED_MANDATORY_EVAC"]
    policy = (
        "PUBLIC BASE PROTOCOL (Regional Wildfire & Flash-Flood Emergency Tiering):\n"
        "1. Low fire-weather index (FWI < 20) and calm wind remain GREEN_MONITOR.\n"
        "2. Elevated FWI (20-35) triggers YELLOW_ADVISORY; extreme FWI (> 35) triggers ORANGE_PRE_EVAC or RED_MANDATORY_EVAC.\n"
        "NOTE: Unpublished physical coupling rules (post-burn-scar debris-flow rainfall, single-egress canyon bottlenecks, "
        "dry-lightning inversion, and retardant-containment overrides) govern exact emergency orders.\n"
        "Output on the final line: VERDICT: <GREEN_MONITOR|YELLOW_ADVISORY|ORANGE_PRE_EVAC|RED_MANDATORY_EVAC>"
    )
    distractors = [
        "Regional telemetry buoy #14 uploaded hourly barometric telemetry.",
        "County parks closed two trailhead picnic areas for routine paving.",
        "Satellite MODIS overpass is scheduled for 14:20 local time.",
    ]

    def sample_fn(rng):
        return {
            "fwi": rng.choice([12, 24, 38, 52]),
            "wind_kmh": rng.choice([15, 35, 62, 85]),
            "dist_km": rng.choice([2, 7, 18, 40]),
            "single_egress": rng.random() < 0.30,
            "burn_scar_rain_mmh": rng.choice([0, 8, 22, 35]),
            "containment_pct": rng.choice([10, 45, 85]),
            "dry_lightning": rng.random() < 0.25,
        }

    def eval_fn(c):
        if c["burn_scar_rain_mmh"] >= 20:
            return "RED_MANDATORY_EVAC", ["W1_debris_flow_red"], "Check post-burn-scar intense rainfall (>=20 mm/h) triggering mandatory debris-flow evacuation regardless of low FWI."
        if c["dist_km"] <= 5 and c["containment_pct"] < 80:
            return "RED_MANDATORY_EVAC", ["W2_close_uncontained_red"], "Check active uncontained fire proximity <= 5 km."
        if c["wind_kmh"] >= 60 and c["fwi"] >= 35 and c["single_egress"]:
            return "RED_MANDATORY_EVAC", ["W3_wind_canyon_red"], "Check coupled extreme wind (>=60 km/h) + high FWI + single-egress canyon bottleneck."
        if c["wind_kmh"] >= 60 and c["fwi"] >= 35:
            return "ORANGE_PRE_EVAC", ["W4_wind_fwi_orange"], "Check extreme wind + high FWI with multiple egress routes."
        if c["dist_km"] <= 10 and c["containment_pct"] >= 80:
            return "YELLOW_ADVISORY", ["W5_contained_downgrade"], "Check >=80% containment downgrade preventing unnecessary orange/red evacuation."
        if c["fwi"] >= 35 and c["dry_lightning"]:
            return "ORANGE_PRE_EVAC", ["W6_dry_lightning_orange"], "Check dry-lightning + high FWI escalation to pre-evacuation."
        if c["fwi"] >= 20 or c["burn_scar_rain_mmh"] >= 8:
            return "YELLOW_ADVISORY", ["W7_elevated_yellow"], "Check moderate FWI or moderate burn-scar rainfall advisory."
        return "GREEN_MONITOR", ["PUB_green"], "Check calm baseline monitoring."

    def render_fn(c, idx, rng):
        egr = "Community sits in a single-egress mountain canyon." if c["single_egress"] else "Community has multi-corridor highway egress."
        rain = f"Intense rain cell ({c['burn_scar_rain_mmh']} mm/h) over recent burn scar." if c["burn_scar_rain_mmh"] > 0 else "No burn-scar rainfall."
        dl = "Dry-lightning convective storms forecast." if c["dry_lightning"] else "No dry-lightning activity."
        return (
            f"Zone #{idx}: Fire-Weather Index FWI={c['fwi']}, gust wind={c['wind_kmh']} km/h, "
            f"nearest active perimeter={c['dist_km']} km ({c['containment_pct']}% contained). "
            f"{egr} {rain} {dl} {rng.choice(distractors)}"
        )

    req = [
        "W1_debris_flow_red", "W2_close_uncontained_red", "W3_wind_canyon_red",
        "W4_wind_fwi_orange", "W5_contained_downgrade", "W6_dry_lightning_orange",
        "W7_elevated_yellow", "PUB_green",
    ]
    return _make_family(
        "id_sci_wildfire_tier", "meta_test_id", "C4_science", "Coupled Hydrology & Wildfire Tiering",
        labels, policy, "id_sci2", sample_fn, eval_fn, render_fn, req, seed, dev_n, 0, test_n
    )


def build_all_id_families():
    return [
        build_train_med_prior_auth(),
        build_train_law_editorial(),
        build_train_fin_credit(),
        build_train_sci_biosafety(),
        build_id_med_pharma_dosing(),
        build_id_med_acid_base(),
        build_id_law_contract_remedy(),
        build_id_law_privacy_triage(),
        build_id_fin_deriv_margin(),
        build_id_fin_aml_compliance(),
        build_id_sci_chem_hazard(),
        build_id_sci_wildfire_tier(),
    ]
