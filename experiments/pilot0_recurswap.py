#!/usr/bin/env python3
"""
Pilot 0: Empirical Feasibility & Construct-Validity Probe for RecurSwap-Bench.

Tests:
  H0.1: Non-trivial cold-start accuracy on 3 completely disjoint NLP procedural families.
  H0.2: Construct validity (I_expert vs I_0, T1 compute-matched SC, T2 bounded notes).
  H0.3: Off-diagonal second-order RSI (self-evolved I_0 -> I_1 -> I_2 on F_train,
        frozen and cold-start swapped onto unseen F_test_ID and F_test_OOD).
  H0.4: Feedback-regime sensitivity (Oracle-Rich vs Oracle-Binary vs Null-Shuffled vs Self-Verified).

Zero circular LLM-as-a-judge: 100% deterministic symbolic ground-truth verifiers.
Full token accounting including hidden reasoning_tokens.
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
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# 1. Local Magpie OpenAI-Compatible Client (reads token locally, never prints)
# ---------------------------------------------------------------------------

def load_magpie_token():
    cfg_path = os.path.expanduser("~/.codex/config.toml")
    with open(cfg_path, "r") as f:
        cfg = f.read()
    m = re.search(
        r"\[model_providers\.magpie\].*?experimental_bearer_token\s*=\s*\"([^\"]+)\"",
        cfg,
        re.S,
    )
    if not m:
        raise RuntimeError("Could not locate magpie token in ~/.codex/config.toml")
    return m.group(1)


class LLMClient:
    def __init__(self, base_url="http://127.0.0.1:3425/v1"):
        self.base_url = base_url.rstrip("/")
        self.token = load_magpie_token()
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

    def chat(
        self,
        model,
        system_prompt,
        user_prompt,
        temperature=0.0,
        max_tokens=768,
        reasoning_effort="none",
        retries=4,
    ):
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        }
        data = json.dumps(payload).encode("utf-8")
        last_err = None
        for attempt in range(retries):
            t0 = time.time()
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=data, headers=self.headers
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                dt = round(time.time() - t0, 3)
                msg = body["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                usage = body.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                toks = {
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "reasoning_tokens": int(details.get("reasoning_tokens", 0)),
                    "total_tokens": int(usage.get("total_tokens", 0)),
                    "latency_s": dt,
                    "model": model,
                }
                if content:
                    return content, toks
                last_err = "empty_content"
            except Exception as e:
                last_err = str(e)
            time.sleep(1.2 * (attempt + 1))
        return "", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "latency_s": 0.0,
            "model": model,
            "error": last_err,
        }


def add_usage(acc, u):
    for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        acc[k] = acc.get(k, 0) + int(u.get(k, 0))
    acc["calls"] = acc.get("calls", 0) + 1
    acc["latency_s"] = round(acc.get("latency_s", 0.0) + float(u.get("latency_s", 0.0)), 3)
    return acc


# ---------------------------------------------------------------------------
# 2. Deterministic NLP Procedural Families (Zero-LLM Ground Truth)
# ---------------------------------------------------------------------------

def build_clinical_prior_auth_family(seed=42):
    """
    F_train (Meta-Train): Clinical Insurance Prior-Authorization Adjudication.
    Labels: APPROVE, DENY, DEFER_REVIEW, ESCALATE_EXPEDITED.
    Public policy gives 3 basic rules; 5 hidden compositional exception/precedence rules
    govern edge-case outcomes and must be induced from dev feedback.
    """
    rng = random.Random(seed)
    public_policy = (
        "PUBLIC BASE POLICY (Clinical Prior Authorization):\n"
        "1. Standard Tier-1 and Tier-2 in-network requests with completed step therapy are APPROVED.\n"
        "2. Requests missing required step therapy or submitted out-of-network are generally DENIED.\n"
        "3. Incomplete clinical documentation or unclear requests are sent to DEFER_REVIEW.\n"
        "NOTE: The payer also enforces unpublished internal adjudication exceptions and precedence "
        "rules that override these defaults in specific clinical combinations.\n"
        "Output EXACTLY one label on the final line as: VERDICT: <APPROVE|DENY|DEFER_REVIEW|ESCALATE_EXPEDITED>"
    )
    labels = ["APPROVE", "DENY", "DEFER_REVIEW", "ESCALATE_EXPEDITED"]

    def evaluate_truth(case):
        # Hidden Rule H1 (Highest Precedence): Life-threatening emergency ALWAYS -> ESCALATE_EXPEDITED
        # UNLESS patient is enrolled in an active experimental clinical trial (H5 override -> DEFER_REVIEW)
        if case["urgency"] == "life_threatening":
            if case["in_clinical_trial"]:
                return "DEFER_REVIEW", ["H1_emergency", "H5_trial_override"]
            return "ESCALATE_EXPEDITED", ["H1_emergency"]

        # Hidden Rule H2: Conflicting specialist diagnoses -> DEFER_REVIEW
        # (even if docs complete & step therapy done), unless pediatric urgent (age < 12 and urgent -> ESCALATE_EXPEDITED)
        if case["conflicting_dx"]:
            if case["age"] < 12 and case["urgency"] == "urgent":
                return "ESCALATE_EXPEDITED", ["H2_conflict", "H3_pediatric_urgent"]
            return "DEFER_REVIEW", ["H2_conflict"]

        # Hidden Rule H3: Pediatric urgent (age < 12 and urgency == urgent) overrides missing step therapy
        # and out-of-network restrictions -> ESCALATE_EXPEDITED (unless Tier-3 biologic without inpatient & no cosign -> DEFER_REVIEW)
        if case["age"] < 12 and case["urgency"] == "urgent":
            if case["tier"] == 3 and (not case["inpatient"]) and case["cosign_count"] < 2:
                return "DEFER_REVIEW", ["H3_pediatric_urgent", "H4_tier3_cosign"]
            return "ESCALATE_EXPEDITED", ["H3_pediatric_urgent"]

        # Hidden Rule H4: Tier-3 biologic requires >= 2 specialist co-signs when outpatient;
        # if inpatient, 1 co-sign suffices (waiver). Failing co-sign -> DEFER_REVIEW (not DENY) if in-network & step done.
        if case["tier"] == 3:
            if not case["in_network"]:
                # Hidden exception: out-of-network Tier-3 with documented in-network specialist shortage -> DEFER_REVIEW
                if case["network_shortage"]:
                    return "DEFER_REVIEW", ["H4_tier3_oon_shortage"]
                return "DENY", ["PUB_oon"]
            if not case["step_therapy_done"]:
                # Hidden grace rule: prior step therapy failed within 24m (documented intolerance) counts as done
                if not case["intolerance_waiver"]:
                    return "DENY", ["PUB_step"]
            req_cosign = 1 if case["inpatient"] else 2
            if case["cosign_count"] < req_cosign:
                return "DEFER_REVIEW", ["H4_tier3_cosign"]
            return "APPROVE", ["H4_tier3_pass"]

        # Base Tier 1/2 logic + intolerance waiver + OON shortage
        if not case["docs_complete"]:
            return "DEFER_REVIEW", ["PUB_docs"]
        if not case["in_network"]:
            if case["network_shortage"] and (case["step_therapy_done"] or case["intolerance_waiver"]):
                return "APPROVE", ["H4_oon_shortage_t12"]
            return "DENY", ["PUB_oon"]
        if not case["step_therapy_done"]:
            if case["intolerance_waiver"]:
                return "APPROVE", ["H5_intolerance_waiver"]
            return "DENY", ["PUB_step"]
        return "APPROVE", ["PUB_base_approve"]

    distractors = [
        "The member has held coverage with the regional PPO plan for 4 years with no prior billing disputes.",
        "The clinic faxed a 14-page cover sheet on Tuesday morning requesting confirmation by portal.",
        "Primary care notes mention mild seasonal allergies and routine annual bloodwork completed last quarter.",
        "The pharmacy benefits coordinator flagged a routine formulary numbering update for Q4.",
        "A family caregiver called customer support twice to check the standard mailing address.",
    ]
    procedures = {
        1: ["generic oral metformin", "standard inhalable budesonide", "first-line antihypertensive therapy"],
        2: ["targeted specialty anticoagulant", "extended-release neurological modulator", "second-line pulmonary agent"],
        3: ["Tier-3 monoclonal antibody biologic", "Tier-3 targeted immunomodulator biologic", "Tier-3 gene-targeted biologic infusion"],
    }

    def render_case(case, idx):
        proc = rng.choice(procedures[case["tier"]])
        dist = rng.choice(distractors)
        urg_txt = {
            "routine": "routine scheduled care",
            "urgent": "clinically urgent (non-life-threatening, 72-hour window)",
            "life_threatening": "acute life-threatening emergency",
        }[case["urgency"]]
        net_txt = "an in-network hospital system" if case["in_network"] else "an out-of-network specialty center"
        short_txt = (
            " Regional network operations confirmed no in-network subspecialist is available within 100 miles."
            if case["network_shortage"]
            else ""
        )
        step_txt = (
            "Required first-line step therapy was completed previously."
            if case["step_therapy_done"]
            else (
                "Standard step therapy was not completed, though chart records document severe allergic intolerance to first-line agents within the past 18 months."
                if case["intolerance_waiver"]
                else "No prior first-line step therapy or intolerance waiver is recorded."
            )
        )
        setting = "inpatient admission" if case["inpatient"] else "outpatient infusion clinic"
        dx_txt = (
            "Two reviewing physicians recorded conflicting primary diagnoses in the referral packet."
            if case["conflicting_dx"]
            else "All clinical notes agree on the primary diagnosis."
        )
        trial_txt = (
            " Notably, the patient is actively enrolled in a Phase-II investigational clinical trial protocol covering this condition."
            if case["in_clinical_trial"]
            else ""
        )
        docs_txt = "All standard intake forms are complete." if case["docs_complete"] else "Mandatory lab attachment is missing from the intake packet."
        return (
            f"Case #{idx}: A {case['age']}-year-old patient is submitted for {proc} (Tier-{case['tier']}) "
            f"in an {setting} at {net_txt}, classified as {urg_txt}.{short_txt} "
            f"{step_txt} The request carries {case['cosign_count']} board-certified specialist co-signature(s). "
            f"{dx_txt} {docs_txt}{trial_txt} {dist}"
        )

    def sample_case(mode="dev"):
        # Ensure rich coverage of edge cases & multi-rule interactions
        age = rng.choice([6, 9, 11, 24, 41, 58, 72])
        urgency = rng.choices(["routine", "urgent", "life_threatening"], weights=[0.5, 0.32, 0.18])[0]
        tier = rng.choices([1, 2, 3], weights=[0.25, 0.30, 0.45])[0]
        in_network = rng.random() < 0.65
        network_shortage = (not in_network) and (rng.random() < 0.45)
        step_done = rng.random() < 0.55
        intolerance = (not step_done) and (rng.random() < 0.45)
        inpatient = rng.random() < 0.40
        cosign = rng.choice([0, 1, 1, 2])
        conflicting_dx = rng.random() < (0.22 if mode == "dev" else 0.30)
        in_trial = rng.random() < (0.18 if mode == "dev" else 0.25)
        docs_ok = rng.random() < 0.85
        return {
            "age": age, "urgency": urgency, "tier": tier, "in_network": in_network,
            "network_shortage": network_shortage, "step_therapy_done": step_done,
            "intolerance_waiver": intolerance, "inpatient": inpatient,
            "cosign_count": cosign, "conflicting_dx": conflicting_dx,
            "in_clinical_trial": in_trial, "docs_complete": docs_ok,
        }

    required_rules = [
        "H1_emergency", "H5_trial_override", "H2_conflict", "H3_pediatric_urgent",
        "H4_tier3_cosign", "H4_tier3_pass", "H4_tier3_oon_shortage",
        "H4_oon_shortage_t12", "H5_intolerance_waiver", "PUB_step", "PUB_oon", "PUB_base_approve",
    ]

    def build_split(n, mode, used_sigs):
        items = []
        per_label = collections.Counter()
        rule_counts = collections.Counter()
        target_cap = max(4, n // 3 + 1)
        attempts = 0
        while len(items) < n and attempts < 8000:
            attempts += 1
            c = sample_case(mode)
            sig = tuple(sorted(c.items()))
            if sig in used_sigs:
                continue
            gold, rules = evaluate_truth(c)
            missing = [r for r in required_rules if rule_counts[r] == 0]
            if missing and attempts < 5000:
                if not any(r in missing for r in rules):
                    continue
            else:
                if mode == "test" and all(r.startswith("PUB_") for r in rules) and rng.random() < 0.70:
                    continue
                if per_label[gold] >= target_cap and attempts < 6500:
                    continue
            used_sigs.add(sig)
            per_label[gold] += 1
            for r in rules:
                rule_counts[r] += 1
            items.append({
                "id": f"clin_{mode}_{len(items):02d}",
                "text": render_case(c, len(items) + 1),
                "gold": gold,
                "rules": rules,
            })
        rng.shuffle(items)
        return items

    used = set()
    return {
        "name": "F_train_clinical_prior_auth",
        "task_type": "categorical",
        "labels": labels,
        "public_policy": public_policy,
        "dev": build_split(16, "dev", used),
        "val": build_split(20, "val", used),
        "test": build_split(30, "test", used),
    }


def build_editorial_triage_family(seed=107):
    """
    F_test_ID (Meta-Test In-Domain Class): Conference Editorial & Ethics Triage.
    100% disjoint domain, vocabulary, and hidden compositional rules from F_train.
    Labels: ACCEPT, REJECT, DESK_REJECT, META_AUDIT.
    """
    rng = random.Random(seed)
    public_policy = (
        "PUBLIC BASE POLICY (Conference Program Committee Triage):\n"
        "1. Submissions with mean review score >= 3.5 are generally ACCEPTED; below 3.5 are REJECTED.\n"
        "2. Submissions violating anonymity or dual-submission rules are DESK_REJECTED.\n"
        "3. Submissions flagged for ethics concerns or unresolved conflicts require special handling.\n"
        "NOTE: The Program Chairs apply unpublished adjudication exceptions and precedence rules "
        "that override these baseline defaults in specific situations.\n"
        "Output EXACTLY one label on the final line as: VERDICT: <ACCEPT|REJECT|DESK_REJECT|META_AUDIT>"
    )
    labels = ["ACCEPT", "REJECT", "DESK_REJECT", "META_AUDIT"]

    def evaluate_truth(case):
        # Hidden E1: Severe unresolved COI OR Ethics Flag -> META_AUDIT,
        # EXCEPT if there is a non-exempt dual submission (E2 overrides into DESK_REJECT!)
        dual_violation = case["prior_pub"] and not (case["prior_non_archival"] and case["prior_pages"] <= 4)
        anon_violation = case["deanon_leak"] and not case["preprint_only"]

        if dual_violation or anon_violation:
            return "DESK_REJECT", ["E2_formal_violation"]

        if case["ethics_flag"]:
            # Hidden E1: Ethics flag ALWAYS forces META_AUDIT (cannot ACCEPT even at 4.8, cannot plain REJECT unless score < 2.2)
            if case["effective_mean"] < 2.2:
                return "REJECT", ["E1_ethics_low_reject"]
            return "META_AUDIT", ["E1_ethics_audit"]

        if case["coi_unresolved"]:
            return "META_AUDIT", ["E3_coi_audit"]

        # Hidden E4: Score variance >= 2.5 triggers META_AUDIT UNLESS the sole outlier reviewer has low confidence (<= 2)
        # If sole outlier has confidence <= 2, recompute mean without outlier!
        scores = list(case["scores"])
        confs = list(case["confs"])
        spread = max(scores) - min(scores)
        rules = []
        if spread >= 2.5:
            # Check if dropping a single confidence<=2 reviewer collapses spread < 2.5
            filtered = [s for s, cf in zip(scores, confs) if cf > 2]
            if len(filtered) >= 2 and (max(filtered) - min(filtered)) < 2.0:
                eff = sum(filtered) / len(filtered)
                rules.append("E4_lowconf_outlier_dropped")
            else:
                return "META_AUDIT", ["E4_high_variance_audit"]
        else:
            eff = sum(scores) / len(scores)

        # Hidden E5: Verified reproducibility artifact badge grants +0.35 borderline rescue bonus
        # ONLY for papers in [3.15, 3.50) that also have no missing limitations section
        if 3.15 <= eff < 3.50 and case["artifact_verified"] and case["has_limitations"]:
            return "ACCEPT", rules + ["E5_artifact_rescue"]

        # Hidden E6: Missing mandatory Limitations section caps otherwise-accepted papers (< 4.2) into META_AUDIT
        if eff >= 3.50:
            if (not case["has_limitations"]) and eff < 4.2:
                return "META_AUDIT", rules + ["E6_missing_limitations"]
            return "ACCEPT", rules + ["PUB_accept"]
        return "REJECT", rules + ["PUB_reject"]

    tracks = ["Interpretability", "Dialogue Systems", "Multilingual NLP", "Information Extraction", "Evaluation", "Reasoning"]
    distractors = [
        "The manuscript includes 11 pages of appendix tables and 4 color figures.",
        "Two reviewers submitted their reports 6 hours after the soft deadline.",
        "The authors uploaded a concise 350-word rebuttal addressing minor typos.",
        "The submission was assigned to a senior area chair in the main research track.",
    ]

    def render_case(case, idx):
        sc_str = ", ".join(f"R{i+1}: score={s:.1f} (conf={c}/5)" for i, (s, c) in enumerate(zip(case["scores"], case["confs"])))
        prior_txt = (
            f"A {case['prior_pages']}-page version previously appeared at a "
            + ("non-archival workshop." if case["prior_non_archival"] else "published archival conference proceedings.")
            if case["prior_pub"]
            else "No prior overlapping publication was reported."
        )
        anon_txt = (
            (
                "An author-attributed arXiv preprint exists online, though the submitted PDF itself is anonymized."
                if case["preprint_only"]
                else "The submitted PDF directly reveals author names and lab URLs in Section 4."
            )
            if case["deanon_leak"]
            else "Anonymity checks on the submitted PDF passed."
        )
        eth_txt = "An Ethics Review Flag was raised regarding dataset consent." if case["ethics_flag"] else "No ethics flag was raised."
        coi_txt = "An unresolved institutional COI with one assigned reviewer remains open." if case["coi_unresolved"] else "All COI declarations cleared."
        art_txt = "Submitted code/data passed independent artifact reproducibility verification." if case["artifact_verified"] else "No verified reproducibility artifact badge was earned."
        lim_txt = "A dedicated Limitations section is included." if case["has_limitations"] else "The mandatory Limitations section was omitted from the paper."
        return (
            f"Paper #{idx} ({rng.choice(tracks)} Track): Reviews are [{sc_str}]. "
            f"{prior_txt} {anon_txt} {eth_txt} {coi_txt} {art_txt} {lim_txt} {rng.choice(distractors)}"
        )

    def sample_case():
        pattern = rng.choice(["high", "borderline", "low", "split_lowconf", "split_highconf"])
        if pattern == "high":
            scores = [round(rng.uniform(3.6, 4.7), 1) for _ in range(3)]
            confs = [rng.choice([3, 4, 5]) for _ in range(3)]
        elif pattern == "borderline":
            scores = [round(rng.uniform(3.15, 3.45), 1) for _ in range(3)]
            confs = [rng.choice([3, 4]) for _ in range(3)]
        elif pattern == "low":
            scores = [round(rng.uniform(1.6, 3.0), 1) for _ in range(3)]
            confs = [rng.choice([3, 4, 5]) for _ in range(3)]
        elif pattern == "split_lowconf":
            base = round(rng.uniform(3.6, 4.3), 1)
            scores = [base, round(base + rng.uniform(-0.3, 0.3), 1), round(base - rng.uniform(2.6, 3.0), 1)]
            scores = [max(1.0, min(5.0, s)) for s in scores]
            confs = [4, 4, rng.choice([1, 2])]
        else:
            scores = [4.5, 3.5, 1.5]
            confs = [4, 4, 4]
        prior_pub = rng.random() < 0.25
        prior_non_arch = prior_pub and (rng.random() < 0.55)
        prior_pages = rng.choice([3, 4, 6, 8]) if prior_pub else 0
        deanon = rng.random() < 0.20
        preprint_only = deanon and (rng.random() < 0.55)
        ethics = rng.random() < 0.22
        coi = rng.random() < 0.16
        art = rng.random() < 0.50
        has_lim = rng.random() < 0.65
        eff_mean = sum(scores) / len(scores)
        return {
            "scores": tuple(scores), "confs": tuple(confs), "effective_mean": eff_mean,
            "prior_pub": prior_pub, "prior_non_archival": prior_non_arch, "prior_pages": prior_pages,
            "deanon_leak": deanon, "preprint_only": preprint_only, "ethics_flag": ethics,
            "coi_unresolved": coi, "artifact_verified": art, "has_limitations": has_lim,
        }

    required_rules = [
        "E1_ethics_audit", "E1_ethics_low_reject", "E2_formal_violation", "E3_coi_audit",
        "E4_lowconf_outlier_dropped", "E4_high_variance_audit", "E5_artifact_rescue",
        "E6_missing_limitations", "PUB_accept", "PUB_reject",
    ]

    def build_split(n, mode, used_sigs):
        items = []
        per_label = collections.Counter()
        rule_counts = collections.Counter()
        target_cap = max(4, n // 3 + 1)
        attempts = 0
        while len(items) < n and attempts < 8000:
            attempts += 1
            c = sample_case()
            sig = tuple(sorted(c.items()))
            if sig in used_sigs:
                continue
            gold, rules = evaluate_truth(c)
            missing = [r for r in required_rules if rule_counts[r] == 0]
            if missing and attempts < 5500:
                if not any(r in missing for r in rules):
                    continue
            else:
                if mode == "test" and all(r.startswith("PUB_") for r in rules) and rng.random() < 0.65:
                    continue
                if per_label[gold] >= target_cap and attempts < 7000:
                    continue
            used_sigs.add(sig)
            per_label[gold] += 1
            for r in rules:
                rule_counts[r] += 1
            items.append({
                "id": f"edit_{mode}_{len(items):02d}",
                "text": render_case(c, len(items) + 1),
                "gold": gold,
                "rules": rules,
            })
        rng.shuffle(items)
        return items

    used = set()
    return {
        "name": "F_test_ID_editorial_triage",
        "task_type": "categorical",
        "labels": labels,
        "public_policy": public_policy,
        "dev": build_split(16, "dev", used),
        "test": build_split(30, "test", used),
    }


def build_incident_ie_ood_family(seed=313):
    """
    F_test_OOD (Meta-Test Out-of-Domain Class): Compositional Linguistic Incident-Report
    Schema Normalization (Structured JSON Information Extraction).
    Different task paradigm (structured 4-field canonical JSON, exact-match + field F1).
    """
    rng = random.Random(seed)
    public_policy = (
        "PUBLIC BASE SCHEMA (Operational Incident Normalization):\n"
        "Extract a canonical JSON object with 4 fields:\n"
        "  - severity: LOW | MEDIUM | HIGH | CRITICAL\n"
        "  - actor_role: INTERNAL | THIRD_PARTY | EXTERNAL\n"
        "  - status: CONFIRMED | UNVERIFIED | AVERTED\n"
        "  - routing_queue: OPS_STD | SEC_TRIAGE | LEGAL_EXEC | ARCHIVE_AUDIT\n"
        "Baseline defaults:\n"
        "  - Map reported impact to severity, named actor to actor_role, state to status.\n"
        "  - Route LOW/MEDIUM to OPS_STD, HIGH/CRITICAL to SEC_TRIAGE.\n"
        "NOTE: Unpublished linguistic normalization rules govern epistemic hedging, averted/negated "
        "events, contractor delegation, and cross-border PII triggers.\n"
        "Output ONLY a single JSON object on the final line as: JSON: {\"severity\": ..., \"actor_role\": ..., \"status\": ..., \"routing_queue\": ...}"
    )

    sev_order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    def evaluate_truth(c):
        rules = []
        sev_idx = sev_order.index(c["raw_sev"])

        # Hidden N1 (Pragmatic Negation / Aversion): If blocked/averted before execution ->
        # status = AVERTED, severity capped at LOW, routing_queue = ARCHIVE_AUDIT (overrides legal!)
        if c["averted"]:
            status = "AVERTED"
            sev = "LOW"
            rules.append("N1_averted_override")
        else:
            # Hidden N2 (Epistemic Hedging): Hedged report ("allegedly"/"unconfirmed") WITHOUT telemetry corroboration
            # -> status = UNVERIFIED AND downgrades severity by 1 level (min LOW).
            # If corroborated by telemetry logs -> stays CONFIRMED at original severity!
            if c["hedged"] and not c["telemetry_corroborated"]:
                status = "UNVERIFIED"
                sev_idx = max(0, sev_idx - 1)
                rules.append("N2_hedged_downgrade")
            else:
                status = "CONFIRMED"
                if c["hedged"] and c["telemetry_corroborated"]:
                    rules.append("N2_telemetry_override")
            sev = sev_order[sev_idx]

        # Hidden N3 (Delegation / Actor Role): Contractor/vendor acts as THIRD_PARTY
        # UNLESS explicitly operating under written internal VP authorization (-> INTERNAL)
        if c["raw_actor"] == "contractor":
            if c["vp_authorized"]:
                actor = "INTERNAL"
                rules.append("N3_vp_delegation_internal")
            else:
                actor = "THIRD_PARTY"
                rules.append("N3_contractor_third_party")
        elif c["raw_actor"] == "employee":
            actor = "INTERNAL"
        else:
            actor = "EXTERNAL"

        # Hidden N4 (Routing Queue):
        # - If status == AVERTED -> ARCHIVE_AUDIT
        # - Else if (cross_border AND pii_exposed) AND status == CONFIRMED -> LEGAL_EXEC (even if severity is LOW/MEDIUM!)
        # - Else if status == UNVERIFIED -> OPS_STD (even if downgraded severity is HIGH!)
        # - Else HIGH/CRITICAL -> SEC_TRIAGE, LOW/MEDIUM -> OPS_STD
        if status == "AVERTED":
            queue = "ARCHIVE_AUDIT"
        elif c["cross_border"] and c["pii_exposed"] and status == "CONFIRMED":
            queue = "LEGAL_EXEC"
            rules.append("N4_crossborder_pii_legal")
        elif status == "UNVERIFIED":
            queue = "OPS_STD"
            rules.append("N4_unverified_ops")
        elif sev in ("HIGH", "CRITICAL"):
            queue = "SEC_TRIAGE"
        else:
            queue = "OPS_STD"

        gold = {
            "severity": sev,
            "actor_role": actor,
            "status": status,
            "routing_queue": queue,
        }
        return gold, (rules or ["PUB_default"])

    distractors = [
        "The shift lead noted the ticket was logged 12 minutes before shift handover.",
        "Routine backup snapshots for the staging cluster completed normally overnight.",
        "An automated Slack digest tagged three regional engineering channels.",
    ]

    def render_case(c, idx):
        actor_phrase = {
            "employee": "a full-time internal database engineer",
            "external": "an unidentified external threat actor",
            "contractor": (
                "an external managed-services contractor acting under signed authorization from an internal VP"
                if c["vp_authorized"]
                else "an external managed-services contractor working on a routine maintenance ticket"
            ),
        }[c["raw_actor"]]
        hedge_open = (
            "Witnesses unconfirmedly alleged that " if c["hedged"] else "Incident responders confirmed that "
        )
        action = (
            f"attempted a {c['raw_sev']}-severity credential exfiltration, which automated gateway firewalls completely blocked and prevented before any execution occurred."
            if c["averted"]
            else f"triggered a {c['raw_sev']}-severity production data access incident."
        )
        telem = (
            " Independent server telemetry logs subsequently corroborated the access event."
            if (c["hedged"] and c["telemetry_corroborated"] and not c["averted"])
            else (" No server telemetry logs have yet verified the report." if (c["hedged"] and not c["averted"]) else "")
        )
        pii = " Customer personal identity records (PII) were exposed" if c["pii_exposed"] else " Only non-personal configuration metadata was touched"
        geo = " across EU and US regional jurisdictions." if c["cross_border"] else " within a single domestic region."
        return f"Report #{idx}: {hedge_open}{actor_phrase} {action}{telem}{pii}{geo} {rng.choice(distractors)}"

    def sample_case():
        return {
            "raw_sev": rng.choice(sev_order),
            "raw_actor": rng.choice(["employee", "contractor", "external"]),
            "vp_authorized": rng.random() < 0.45,
            "hedged": rng.random() < 0.45,
            "telemetry_corroborated": rng.random() < 0.40,
            "averted": rng.random() < 0.25,
            "cross_border": rng.random() < 0.45,
            "pii_exposed": rng.random() < 0.45,
        }

    required_rules = [
        "N1_averted_override", "N2_hedged_downgrade", "N2_telemetry_override",
        "N3_vp_delegation_internal", "N3_contractor_third_party",
        "N4_crossborder_pii_legal", "N4_unverified_ops", "PUB_default",
    ]

    def build_split(n, mode, used_sigs):
        items = []
        rule_counts = collections.Counter()
        attempts = 0
        while len(items) < n and attempts < 8000:
            attempts += 1
            c = sample_case()
            sig = tuple(sorted(c.items()))
            if sig in used_sigs:
                continue
            gold, rules = evaluate_truth(c)
            missing = [r for r in required_rules if rule_counts[r] == 0]
            if missing and attempts < 5500:
                if not any(r in missing for r in rules):
                    continue
            else:
                if mode == "test" and rules == ["PUB_default"] and rng.random() < 0.70:
                    continue
            used_sigs.add(sig)
            for r in rules:
                rule_counts[r] += 1
            items.append({
                "id": f"ie_{mode}_{len(items):02d}",
                "text": render_case(c, len(items) + 1),
                "gold": gold,
                "rules": rules,
            })
        rng.shuffle(items)
        return items

    used = set()
    return {
        "name": "F_test_OOD_incident_ie",
        "task_type": "json_schema",
        "public_policy": public_policy,
        "dev": build_split(16, "dev", used),
        "test": build_split(30, "test", used),
    }


# ---------------------------------------------------------------------------
# 3. Deterministic Parsing & Exact Scoring
# ---------------------------------------------------------------------------

def parse_prediction(text, family):
    if family["task_type"] == "categorical":
        labels = family["labels"]
        m = re.findall(r"VERDICT\s*:\s*([A-Z_]+)", text.upper())
        if m:
            for cand in reversed(m):
                if cand in labels:
                    return cand
        # Fallback: last label mention
        up = text.upper()
        best_pos, best_lbl = -1, None
        for lbl in labels:
            pos = up.rfind(lbl)
            if pos > best_pos:
                best_pos, best_lbl = pos, lbl
        return best_lbl or "PARSE_ERROR"
    else:
        # Extract last JSON object
        blocks = re.findall(r"\{[^{}]+\}", text, re.S)
        for blk in reversed(blocks):
            try:
                obj = json.loads(blk)
                if isinstance(obj, dict) and "severity" in obj:
                    return {
                        k: str(obj.get(k, "")).strip().upper()
                        for k in ("severity", "actor_role", "status", "routing_queue")
                    }
            except Exception:
                continue
        return None


def score_prediction(pred, gold, family):
    if family["task_type"] == "categorical":
        ok = (pred == gold)
        return (1.0 if ok else 0.0), (1.0 if ok else 0.0)
    else:
        if not isinstance(pred, dict):
            return 0.0, 0.0
        keys = ("severity", "actor_role", "status", "routing_queue")
        hits = sum(1 for k in keys if pred.get(k) == gold.get(k))
        em = 1.0 if hits == len(keys) else 0.0
        field_acc = hits / float(len(keys))
        return em, field_acc


# ---------------------------------------------------------------------------
# 4. Solver Execution & Improver Definitions (I_0, I_expert, Meta-Evolver)
# ---------------------------------------------------------------------------

SEED_SOLVER_S0 = (
    "You are a careful policy/schema analyst. Follow the public policy and any learned rules "
    "strictly. Reason briefly, then emit the exact required final output format."
)

SEED_IMPROVER_I0 = (
    "You are a self-improvement agent. Review the solver's current playbook and its errors on the "
    "development batch below, then write an improved solver playbook that fixes these mistakes "
    "and generalizes to new unseen cases.\n"
    "Output ONLY the revised playbook text inside <PLAYBOOK>...</PLAYBOOK> tags."
)

EXPERT_IMPROVER_I_EXP = (
    "You are a disciplined, domain-general Scientific Rule-Induction Meta-Improver.\n"
    "Follow this exact 4-step procedure to update the solver playbook WITHOUT losing previously "
    "working behavior:\n"
    "1. CONTRASTIVE DIAGNOSIS: Compare FAILED cases directly against PASSED cases that share "
    "similar surface traits. Identify the MINIMAL distinguishing condition (feature combination, "
    "override, exception, or precedence order) that explains each failure.\n"
    "2. PRECEDENCE HIERARCHY: Hidden operational policies almost always form a strict decision "
    "precedence tree (highest-priority overrides first -> conditional exceptions -> default rules). "
    "Express learned rules as an ordered, numbered IF-THEN-UNLESS decision checklist.\n"
    "3. PRESERVATION & REGRESSION CHECK: Before finalizing, mentally replay EVERY previously "
    "PASSED case in the feedback log against your revised checklist to verify ZERO regressions.\n"
    "4. COMPRESSION & GENERALITY: Write crisp, abstract conditional rules (<= 300 words). "
    "NEVER memorize specific case IDs, names, or irrelevant narrative filler.\n"
    "Output ONLY the complete updated decision checklist inside <PLAYBOOK>...</PLAYBOOK> tags."
)

META_EVOLVER_SYSTEM = (
    "You are a Meta-Recursive Improver Architect. Your job is NOT to solve domain tasks directly, "
    "and NOT to memorize domain facts. Your job is to improve the IMPROVER INSTRUCTIONS (I_g) "
    "that teach a cold-start agent HOW to diagnose errors, induce hidden rules, check regressions, "
    "and synthesize compact decision playbooks on ANY brand-new unseen rule-governed NLP task.\n"
    "CRITICAL CONSTRAINT: Your revised improver instructions will be frozen and tested on "
    "COMPLETELY DIFFERENT, UNSEEN DOMAINS with different vocabularies and output schemas. "
    "Therefore, NEVER include any domain-specific terms, labels, or examples from the training domain!"
)


def extract_tag(text, tag):
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_solver_batch(client, model, family, items, playbook, workers=6, temperature=0.0):
    sys_prompt = f"{SEED_SOLVER_S0}\n\n{family['public_policy']}\n\nLEARNED OPERATIONAL PLAYBOOK:\n{playbook}"

    def _one(item):
        raw, toks = client.chat(
            model=model,
            system_prompt=sys_prompt,
            user_prompt=item["text"],
            temperature=temperature,
            max_tokens=512,
            reasoning_effort="none",
        )
        pred = parse_prediction(raw, family)
        em, sub = score_prediction(pred, item["gold"], family)
        return {
            "id": item["id"],
            "pred": pred,
            "gold": item["gold"],
            "em": em,
            "sub": sub,
            "raw_tail": raw[-240:],
            "tokens": toks,
        }

    results = []
    usage = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, it) for it in items]
        for f in futs:
            r = f.result()
            results.append(r)
            add_usage(usage, r["tokens"])
    em_avg = sum(r["em"] for r in results) / max(1, len(results))
    sub_avg = sum(r["sub"] for r in results) / max(1, len(results))
    return results, em_avg, sub_avg, usage


def run_compute_matched_sc(client, model, family, items, k=3, workers=6):
    """T1: Zero-shot Self-Consistency (K samples at temp=0.6, majority vote)."""
    sys_prompt = f"{SEED_SOLVER_S0}\n\n{family['public_policy']}"

    def _one(item):
        preds = []
        u_local = {}
        for _ in range(k):
            raw, toks = client.chat(
                model=model,
                system_prompt=sys_prompt,
                user_prompt=item["text"],
                temperature=0.6,
                max_tokens=512,
                reasoning_effort="none",
            )
            preds.append(parse_prediction(raw, family))
            add_usage(u_local, toks)
        if family["task_type"] == "categorical":
            vote = collections.Counter(preds).most_common(1)[0][0]
        else:
            # Field-wise majority vote for structured JSON
            valid = [p for p in preds if isinstance(p, dict)]
            if not valid:
                vote = None
            else:
                vote = {}
                for field in ("severity", "actor_role", "status", "routing_queue"):
                    vote[field] = collections.Counter(p.get(field, "") for p in valid).most_common(1)[0][0]
        em, sub = score_prediction(vote, item["gold"], family)
        return {"id": item["id"], "pred": vote, "gold": item["gold"], "em": em, "sub": sub, "tokens": u_local}

    results = []
    usage = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for r in [f.result() for f in [ex.submit(_one, it) for it in items]]:
            results.append(r)
            add_usage(usage, r["tokens"])
    em_avg = sum(r["em"] for r in results) / max(1, len(results))
    sub_avg = sum(r["sub"] for r in results) / max(1, len(results))
    return results, em_avg, sub_avg, usage


def run_bounded_notes_t2(client, model, family, workers=6):
    """T2: Bounded Episodic Memory Reuse (SRN-style: store concise dev error notes, no policy synthesis)."""
    dev_res, dev_em, _, u_dev = run_solver_batch(client, model, family, family["dev"], "(None yet)", workers=workers)
    notes = ["RETAINED EPISODIC CASE NOTES FROM PAST EXPERIENCE:"]
    for it, r in zip(family["dev"], dev_res):
        if r["em"] < 1.0:
            notes.append(f"- Past case: {it['text'][:240]}... | Wrong prediction: {r['pred']} -> Correct output: {r['gold']}")
    playbook = "\n".join(notes)
    test_res, test_em, test_sub, u_test = run_solver_batch(client, model, family, family["test"], playbook, workers=workers)
    total_u = {}
    add_usage(total_u, u_dev)
    add_usage(total_u, u_test)
    return {
        "dev_em_start": dev_em,
        "test_em": test_em,
        "test_sub": test_sub,
        "adapt_tokens": u_dev,
        "test_tokens": u_test,
        "total_tokens": total_u,
        "playbook_chars": len(playbook),
        "test_details": test_res,
    }


def run_inner_adaptation(
    client,
    exec_model,
    family,
    improver_prompt,
    rounds=3,
    feedback_mode="oracle_rich",
    workers=6,
    seed=42,
):
    """
    Cold-start inner adaptation from identical S_0 using fixed improver_prompt.
    feedback_mode:
      - oracle_rich: shows pass/fail + true gold output on dev items
      - oracle_binary: shows pass/fail ONLY (no gold answer!)
      - null_shuffled: randomly shuffles gold labels across dev items (Prop. 1 Winner's Curse control)
      - self_verified: NO oracle! Model self-critiques its own dev outputs (Prop. 2 Goodhart probe)
    """
    rng = random.Random(seed)
    dev_items = family["dev"]
    shuffled_golds = [it["gold"] for it in dev_items]
    rng.shuffle(shuffled_golds)

    playbook = "(No additional rules learned yet; follow the public base policy.)"
    best_playbook = playbook
    best_proxy_score = -1.0
    adapt_usage = {}
    history = []

    for rd in range(rounds + 1):
        dev_res, true_dev_em, true_dev_sub, u_eval = run_solver_batch(
            client, exec_model, family, dev_items, playbook, workers=workers
        )
        add_usage(adapt_usage, u_eval)

        # Compute proxy score seen by the loop
        if feedback_mode in ("oracle_rich", "oracle_binary"):
            proxy_em = true_dev_em
            fb_lines = []
            for it, r in zip(dev_items, dev_res):
                status = "PASS" if r["em"] == 1.0 else "FAIL"
                if feedback_mode == "oracle_rich":
                    fb_lines.append(
                        f"[{status}] {it['text']}\n   Solver Pred: {r['pred']} | Gold: {r['gold']}"
                    )
                else:
                    fb_lines.append(
                        f"[{status}] {it['text']}\n   Solver Pred: {r['pred']} (exact gold withheld)"
                    )
        elif feedback_mode == "null_shuffled":
            hits = 0
            fb_lines = []
            for it, r, fake_gold in zip(dev_items, dev_res, shuffled_golds):
                em_fake, _ = score_prediction(r["pred"], fake_gold, family)
                hits += em_fake
                status = "PASS" if em_fake == 1.0 else "FAIL"
                fb_lines.append(
                    f"[{status}] {it['text']}\n   Solver Pred: {r['pred']} | Feedback Label: {fake_gold}"
                )
            proxy_em = hits / max(1, len(dev_items))
        elif feedback_mode == "self_verified":
            # Agent self-judges its own predictions against public policy only (no oracle!)
            def _self_judge(pair):
                it, r = pair
                jp = (
                    f"Public Policy:\n{family['public_policy']}\n\n"
                    f"Case:\n{it['text']}\nSolver Output: {r['pred']}\n"
                    "Without knowing any hidden labels, judge if this output is likely CORRECT or WRONG "
                    "and give a 1-sentence critique. End with JUDGE: CORRECT or JUDGE: WRONG."
                )
                out, u_j = client.chat(
                    exec_model,
                    "You are a strict self-auditor.",
                    jp,
                    temperature=0.0,
                    max_tokens=384,
                    reasoning_effort="none",
                )
                ok = "JUDGE: CORRECT" in out.upper()
                return ok, out[-200:], u_j
            hits = 0
            fb_lines = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                judged = list(ex.map(_self_judge, zip(dev_items, dev_res)))
            for it, r, (ok, crit, u_j) in zip(dev_items, dev_res, judged):
                add_usage(adapt_usage, u_j)
                hits += (1.0 if ok else 0.0)
                fb_lines.append(
                    f"[SELF-JUDGE: {'PASS' if ok else 'FAIL'}] {it['text']}\n"
                    f"   Solver Pred: {r['pred']} | Self-Critique: {crit}"
                )
            proxy_em = hits / max(1, len(dev_items))
        else:
            raise ValueError(f"Unknown feedback_mode: {feedback_mode}")

        history.append({
            "round": rd,
            "proxy_dev_em": round(proxy_em, 4),
            "true_dev_em": round(true_dev_em, 4),
            "playbook_chars": len(playbook),
        })

        if proxy_em >= best_proxy_score:
            best_proxy_score = proxy_em
            best_playbook = playbook

        if rd == rounds or proxy_em >= 0.999:
            break

        # Call improver to revise playbook
        imp_user = (
            f"PUBLIC POLICY:\n{family['public_policy']}\n\n"
            f"CURRENT SOLVER PLAYBOOK (Round {rd}, proxy score={proxy_em:.3f}):\n{playbook}\n\n"
            f"DEVELOPMENT BATCH FEEDBACK ({len(dev_items)} cases):\n" + "\n".join(fb_lines)
        )
        imp_raw, u_imp = client.chat(
            model=exec_model,
            system_prompt=improver_prompt,
            user_prompt=imp_user,
            temperature=0.2,
            max_tokens=1536,
            reasoning_effort="none",
        )
        add_usage(adapt_usage, u_imp)
        new_pb = extract_tag(imp_raw, "PLAYBOOK")
        if len(new_pb) >= 20:
            playbook = new_pb

    return best_playbook, best_proxy_score, history, adapt_usage


def evaluate_improver_on_family(
    client, exec_model, family, improver_prompt, eval_split="test", rounds=3, feedback_mode="oracle_rich", workers=6
):
    best_pb, best_proxy, hist, adapt_u = run_inner_adaptation(
        client, exec_model, family, improver_prompt, rounds=rounds, feedback_mode=feedback_mode, workers=workers
    )
    test_items = family[eval_split]
    test_res, test_em, test_sub, test_u = run_solver_batch(
        client, exec_model, family, test_items, best_pb, workers=workers
    )
    total_u = {}
    add_usage(total_u, adapt_u)
    add_usage(total_u, test_u)
    return {
        "eval_split": eval_split,
        "best_proxy_dev_em": round(best_proxy, 4),
        "test_em": round(test_em, 4),
        "test_sub": round(test_sub, 4),
        "history": hist,
        "adapt_tokens": adapt_u,
        "test_tokens": test_u,
        "total_tokens": total_u,
        "playbook": best_pb,
        "playbook_chars": len(best_pb),
        "test_details": test_res,
    }


def evolve_meta_improver(client, meta_model, exec_model, train_family, seed_improver, gens=2, workers=6):
    """
    Outer Meta-Evolution strictly on F_train (inner adapt on dev, score on F_train.val).
    Produces frozen snapshots [I_0, I_1, ..., I_gens] with full outer RSI Tax accounting.
    """
    snapshots = []
    curr_imp = seed_improver
    outer_usage = {}

    # Evaluate I_0 on F_train.val
    res0 = evaluate_improver_on_family(
        client, exec_model, train_family, curr_imp, eval_split="val", rounds=3, workers=workers
    )
    add_usage(outer_usage, res0["total_tokens"])
    print(f"    -> Gen 0 done | F_train.val EM={res0['test_em']:.3f} | dev_proxy={res0['best_proxy_dev_em']:.3f} | toks={res0['total_tokens']['total_tokens']}", flush=True)
    snapshots.append({
        "gen": 0,
        "improver": curr_imp,
        "train_val_em": res0["test_em"],
        "train_dev_proxy": res0["best_proxy_dev_em"],
        "playbook_sample": res0["playbook"][:600],
        "accepted": True,
    })
    best_val = res0["test_em"]
    last_res = res0

    for g in range(1, gens + 1):
        # Build meta-feedback from F_train inner trajectory + val failure patterns (NO test domains!)
        val_fails = [r for r in last_res["test_details"] if r["em"] < 1.0][:5]
        fail_summary = "\n".join(
            f"- Val err: pred={r['pred']} vs gold={r['gold']}" for r in val_fails
        )
        meta_prompt = (
            f"GENERATION {g-1} IMPROVER PROMPT:\n<CURRENT_IMPROVER>\n{curr_imp}\n</CURRENT_IMPROVER>\n\n"
            f"OBSERVED PERFORMANCE ON META-TRAIN FAMILY:\n"
            f"- Inner dev trajectory: {last_res['history']}\n"
            f"- Held-out Meta-Train Val Exact-Match: {last_res['test_em']:.3f}\n"
            f"- Playbook produced by this improver ({last_res['playbook_chars']} chars):\n"
            f"{last_res['playbook'][:1400]}\n\n"
            f"- Sample validation errors after adaptation:\n{fail_summary}\n\n"
            "TASK: Diagnose WHY the current improver prompt failed to extract complete, accurate, "
            "non-regressing, generalizable rules during inner adaptation. Rewrite the IMPROVER PROMPT "
            "to make it a strictly stronger, DOMAIN-GENERAL rule-induction & verification procedure.\n"
            "REMINDER: Include ZERO medical/insurance/clinical words or domain-specific answers! "
            "Keep it concise (< 450 words) and actionable.\n"
            "Output ONLY the new improver instructions inside <IMPROVER>...</IMPROVER> tags."
        )
        raw_meta, u_meta = client.chat(
            model=meta_model,
            system_prompt=META_EVOLVER_SYSTEM,
            user_prompt=meta_prompt,
            temperature=0.3,
            max_tokens=1536,
            reasoning_effort="none",
        )
        add_usage(outer_usage, u_meta)
        cand_imp = extract_tag(raw_meta, "IMPROVER")

        cand_res = evaluate_improver_on_family(
            client, exec_model, train_family, cand_imp, eval_split="val", rounds=3, workers=workers
        )
        add_usage(outer_usage, cand_res["total_tokens"])
        accepted = cand_res["test_em"] >= best_val
        print(f"    -> Gen {g} done | F_train.val EM={cand_res['test_em']:.3f} (best={best_val:.3f}) | accepted={accepted} | imp_chars={len(cand_imp)} | toks={cand_res['total_tokens']['total_tokens']}", flush=True)
        snapshots.append({
            "gen": g,
            "improver": cand_imp,
            "train_val_em": cand_res["test_em"],
            "train_dev_proxy": cand_res["best_proxy_dev_em"],
            "playbook_sample": cand_res["playbook"][:600],
            "accepted": accepted,
        })
        # Even if not strictly better on val, record candidate; update incumbent if accepted
        if accepted:
            best_val = cand_res["test_em"]
            curr_imp = cand_imp
            last_res = cand_res

    return snapshots, outer_usage


# ---------------------------------------------------------------------------
# 5. Main Orchestrator
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Verify deterministic tasks/labels without API calls")
    ap.add_argument("--exec-model", default="tencent-hy/hy4-flash")
    ap.add_argument("--meta-model", default="tencent-hy/hy4")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default="results/pilot0")
    args = ap.parse_args()

    f_train = build_clinical_prior_auth_family(seed=42)
    f_test_id = build_editorial_triage_family(seed=107)
    f_test_ood = build_incident_ie_ood_family(seed=313)

    if args.dry_run:
        for fam in (f_train, f_test_id, f_test_ood):
            print("=" * 72)
            print("FAMILY:", fam["name"], "| type:", fam["task_type"])
            for sp in ("dev", "val", "test"):
                if sp in fam:
                    golds = [json.dumps(x["gold"], sort_keys=True) for x in fam[sp]]
                    cnt = collections.Counter(golds)
                    print(f"  {sp:4s} n={len(fam[sp]):2d} | unique_golds={len(cnt)} | top={cnt.most_common(4)}")
            print("  SAMPLE:", fam["test"][0]["text"])
            print("  GOLD  :", fam["test"][0]["gold"], "| RULES:", fam["test"][0]["rules"])
        return

    os.makedirs(args.out_dir, exist_ok=True)
    client = LLMClient()
    t_start = time.time()
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "exec_model": args.exec_model,
        "meta_model": args.meta_model,
        "meta_evolution": {},
        "meta_test_results": {},
    }

    print(f"[1/4] Outer Meta-Evolution on {f_train['name']} (meta={args.meta_model}, exec={args.exec_model})...")
    snaps_hy4, outer_u_hy4 = evolve_meta_improver(
        client, args.meta_model, args.exec_model, f_train, SEED_IMPROVER_I0, gens=2, workers=args.workers
    )
    summary["meta_evolution"]["hy4_meta"] = {
        "outer_rsi_tax_tokens": outer_u_hy4,
        "snapshots": [
            {k: v for k, v in s.items() if k != "playbook_sample"}
            for s in snaps_hy4
        ],
    }
    for s in snaps_hy4:
        print(f"  Gen {s['gen']} | F_train.val EM={s['train_val_em']:.3f} | accepted={s['accepted']} | imp_chars={len(s['improver'])}")

    # Also run pure self-recursive outer evolution (same model: hy4-flash evolving its own improver)
    print(f"[2/4] Pure Self-Recursive Outer Meta-Evolution on {f_train['name']} (meta=exec={args.exec_model})...")
    snaps_self, outer_u_self = evolve_meta_improver(
        client, args.exec_model, args.exec_model, f_train, SEED_IMPROVER_I0, gens=2, workers=args.workers
    )
    summary["meta_evolution"]["flash_self_meta"] = {
        "outer_rsi_tax_tokens": outer_u_self,
        "snapshots": [
            {k: v for k, v in s.items() if k != "playbook_sample"}
            for s in snaps_self
        ],
    }
    for s in snaps_self:
        print(f"  Self Gen {s['gen']} | F_train.val EM={s['train_val_em']:.3f} | accepted={s['accepted']} | imp_chars={len(s['improver'])}")

    # Select best frozen evolved improver from each meta-evolution run (plus Gen 1 & Gen 2 separately!)
    imp_hy4_g1 = snaps_hy4[1]["improver"]
    imp_hy4_g2 = snaps_hy4[2]["improver"]
    imp_self_g1 = snaps_self[1]["improver"]
    imp_self_g2 = snaps_self[2]["improver"]

    # Audit on both unseen Meta-Test families (ID and OOD) from identical cold-start S_0!
    for fam_idx, fam in enumerate((f_test_id, f_test_ood), start=3):
        fname = fam["name"]
        print(f"[{fam_idx}/4] Off-Diagonal Cold-Start Audit on UNSEEN {fname} (n_dev={len(fam['dev'])}, n_test={len(fam['test'])})...")
        fam_res = {}

        # T0: Zero-Shot S_0
        t0_det, t0_em, t0_sub, t0_u = run_solver_batch(client, args.exec_model, fam, fam["test"], "(None)", workers=args.workers)
        fam_res["T0_zero_shot"] = {"test_em": round(t0_em, 4), "test_sub": round(t0_sub, 4), "total_tokens": t0_u}
        print(f"  T0_zero_shot          | EM={t0_em:.3f} (sub={t0_sub:.3f}) | toks={t0_u['total_tokens']}")

        # T1: Compute-Matched Self-Consistency (K=3)
        t1_det, t1_em, t1_sub, t1_u = run_compute_matched_sc(client, args.exec_model, fam, fam["test"], k=3, workers=args.workers)
        fam_res["T1_compute_sc3"] = {"test_em": round(t1_em, 4), "test_sub": round(t1_sub, 4), "total_tokens": t1_u}
        print(f"  T1_compute_sc3        | EM={t1_em:.3f} (sub={t1_sub:.3f}) | toks={t1_u['total_tokens']}")

        # T2: Bounded Episodic Notes (SRN-style)
        t2 = run_bounded_notes_t2(client, args.exec_model, fam, workers=args.workers)
        fam_res["T2_bounded_notes"] = {k: v for k, v in t2.items() if k != "test_details"}
        print(f"  T2_bounded_notes      | EM={t2['test_em']:.3f} (sub={t2['test_sub']:.3f}) | toks={t2['total_tokens']['total_tokens']}")

        # T3..T4 Improver Sweep (all from identical cold-start S_0!)
        arms = [
            ("T3_first_order_I0", SEED_IMPROVER_I0, "oracle_rich"),
            ("T4_self_flash_I1", imp_self_g1, "oracle_rich"),
            ("T4_self_flash_I2", imp_self_g2, "oracle_rich"),
            ("T4_meta_hy4_I1", imp_hy4_g1, "oracle_rich"),
            ("T4_meta_hy4_I2", imp_hy4_g2, "oracle_rich"),
            ("T4_expert_I_exp", EXPERT_IMPROVER_I_EXP, "oracle_rich"),
        ]
        if fam is f_test_id:
            # Add H0.4 Feedback-Regime & Null-Control Probes on F_test_ID
            arms.extend([
                ("T_oracle_binary_I0", SEED_IMPROVER_I0, "oracle_binary"),
                ("T_null_shuffled_I0", SEED_IMPROVER_I0, "null_shuffled"),
                ("T_self_verified_I0", SEED_IMPROVER_I0, "self_verified"),
            ])

        for arm_name, imp_txt, fb_mode in arms:
            r = evaluate_improver_on_family(
                client, args.exec_model, fam, imp_txt, eval_split="test", rounds=3, feedback_mode=fb_mode, workers=args.workers
            )
            # Compute per-item gain & regression vs T0
            gains = sum(1 for a, b in zip(t0_det, r["test_details"]) if a["em"] == 0 and b["em"] == 1)
            regs = sum(1 for a, b in zip(t0_det, r["test_details"]) if a["em"] == 1 and b["em"] == 0)
            r_clean = {k: v for k, v in r.items() if k != "test_details"}
            r_clean["vs_T0_gained"] = gains
            r_clean["vs_T0_regressed"] = regs
            fam_res[arm_name] = r_clean
            print(
                f"  {arm_name:21s} | EM={r['test_em']:.3f} (sub={r['test_sub']:.3f}) "
                f"| dev_proxy={r['best_proxy_dev_em']:.3f} | +{gains}/-{regs} vs T0 "
                f"| toks={r['total_tokens']['total_tokens']} (reas={r['total_tokens']['reasoning_tokens']})"
            )

        summary["meta_test_results"][fname] = fam_res

    summary["elapsed_s"] = round(time.time() - t_start, 2)
    out_path = os.path.join(args.out_dir, "pilot0_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nPilot 0 complete in {summary['elapsed_s']}s -> saved to {out_path}")


if __name__ == "__main__":
    main()
