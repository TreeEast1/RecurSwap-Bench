"""
Out-of-Domain Procedural Families (Classes 5 & 6 — NEVER seen in Meta-Train!).

6 completely unseen NLP paradigms & domains:
  Class 5 (Literature, Rhetoric, Philology & Pragmatics — OOD #1):
    13. ood_lit_narratology_json    (4-field JSON: Classical Narratology & Irony Schema)
    14. ood_lit_philology           (Categorical: Classical Manuscript Stemma & Interpolation)
    15. ood_lit_pragmatics_json     (4-field JSON: Diplomatic Speech-Act & Politeness Register)
  Class 6 (Ontology-Shifting Structured IE & Executable Semantic Parsing — OOD #2):
    16. ood_ie_cyber_incident_json  (4-field JSON: Cybersecurity Epistemic Hedging/Aversion IE)
    17. ood_ie_pharmacovig_json     (4-field JSON: Pharmacovigilance Adverse-Event JSON IE)
    18. ood_sem_policy_dsl          (Executable Policy-DSL AST Semantic Parsing!)
"""

import random
from .common import build_balanced_split


def _make_ood_family(
    name, domain_class, domain_name, task_type, public_policy,
    prefix, sample_fn, eval_fn, render_fn, required_rules, seed,
    labels=None, schema_keys=None, dev_n=24, test_n=50,
):
    rng = random.Random(seed)
    used = set()
    dev, dev_rc = build_balanced_split(
        prefix, "dev", dev_n, sample_fn, eval_fn, render_fn, required_rules, used, rng, min_per_rule=2
    )
    test, test_rc = build_balanced_split(
        prefix, "test", test_n, sample_fn, eval_fn, render_fn, required_rules, used, rng, min_per_rule=3
    )
    fam = {
        "name": name,
        "split_group": "meta_test_ood",
        "domain_class": domain_class,
        "domain": domain_name,
        "task_type": task_type,
        "public_policy": public_policy,
        "dev": dev,
        "val": [],
        "test": test,
        "dev_rule_counts": dev_rc,
        "test_rule_counts": test_rc,
    }
    if labels:
        fam["labels"] = labels
    if schema_keys:
        fam["schema_keys"] = schema_keys
    return fam


# ---------------------------------------------------------------------------
# 13. [OOD | Class 5: Literature] Classical Narratology & Rhetoric 4-Field JSON
# ---------------------------------------------------------------------------

def build_ood_lit_narratology_json(seed=3001, dev_n=24, test_n=50):
    keys = ["focalization", "reliability", "rhetorical_mode", "editorial_tag"]
    policy = (
        "PUBLIC BASE SCHEMA (Classical Literary Narratology Annotation):\n"
        "Extract a canonical 4-field JSON object:\n"
        "  - focalization: ZERO_OMNISCIENT | INTERNAL_FIXED | EXTERNAL_OBJECTIVE\n"
        "  - reliability: RELIABLE | UNRELIABLE | AMBIGUOUS\n"
        "  - rhetorical_mode: LITERAL | IRONIC_SATIRE | ELEGIAC_TRAGIC\n"
        "  - editorial_tag: CANON_ARCHIVE | CRITICAL_FOOTNOTE | PEDAGOGICAL_CORE\n"
        "Baseline defaults: Map narrative perspective to focalization, narrator consistency to reliability, "
        "tone to rhetorical_mode, and default archival status to CANON_ARCHIVE.\n"
        "NOTE: Unpublished Genette/Booth narratological convention overrides govern free indirect discourse, "
        "dramatic irony vs self-contradiction, frame-narrator distancing, and critical-edition tagging.\n"
        'Output ONLY a single JSON object on the final line as: JSON: {"focalization": ..., "reliability": ..., "rhetorical_mode": ..., "editorial_tag": ...}'
    )
    works = [
        "a 19th-century realist provincial novel", "an epistolary Regency-era manor chronicle",
        "a late-Victorian Gothic confession manuscript", "an Enlightenment picaresque travel satire",
    ]
    distractors = [
        "The passage appears near the opening of Chapter IV in the 1898 folio edition.",
        "Two marginal pencil marks from an unknown 1920s reader survive on leaf 42.",
        "Typesetting uses long-s ligatures only in the introductory epigraph.",
    ]

    def sample_fn(rng):
        return {
            "person": rng.choice(["first_person", "third_person_mind", "third_person_camera"]),
            "free_indirect": rng.random() < 0.35,
            "self_contradicts": rng.random() < 0.32,
            "frame_narrator_corroborates": rng.random() < 0.42,
            "hyperbolic_praise_of_folly": rng.random() < 0.35,
            "mourning_register": rng.random() < 0.25,
            "archaic_allusion": rng.random() < 0.40,
        }

    def eval_fn(c):
        rules = []
        # Hidden N1: Third-person omniscient USING free indirect discourse shifts focalization -> INTERNAL_FIXED!
        if c["person"] == "first_person":
            foc = "INTERNAL_FIXED"
        elif c["person"] == "third_person_mind":
            if c["free_indirect"]:
                foc = "INTERNAL_FIXED"
                rules.append("LN1_fid_shifts_internal")
            else:
                foc = "ZERO_OMNISCIENT"
        else:
            foc = "EXTERNAL_OBJECTIVE"

        # Hidden N2: Self-contradiction -> UNRELIABLE, UNLESS frame narrator independently corroborates core facts -> AMBIGUOUS;
        # External objective camera without contradiction -> RELIABLE
        if c["self_contradicts"]:
            if c["frame_narrator_corroborates"]:
                rel = "AMBIGUOUS"
                rules.append("LN2_frame_corrob_ambig")
            else:
                rel = "UNRELIABLE"
                rules.append("LN2_contradict_unrel")
        else:
            rel = "RELIABLE"

        # Hidden N3: Hyperbolic praise of folly -> IRONIC_SATIRE (overrides mourning register!)
        if c["hyperbolic_praise_of_folly"]:
            mode = "IRONIC_SATIRE"
            rules.append("LN3_hyperbole_ironic")
        elif c["mourning_register"]:
            mode = "ELEGIAC_TRAGIC"
            rules.append("LN3_mourning_elegiac")
        else:
            mode = "LITERAL"

        # Hidden N4 (Editorial Tag):
        # - UNRELIABLE + IRONIC_SATIRE -> CRITICAL_FOOTNOTE
        # - AMBIGUOUS OR (free_indirect AND archaic_allusion) -> CRITICAL_FOOTNOTE
        # - INTERNAL_FIXED + LITERAL + RELIABLE -> PEDAGOGICAL_CORE
        # - Else -> CANON_ARCHIVE
        if (rel == "UNRELIABLE" and mode == "IRONIC_SATIRE") or rel == "AMBIGUOUS" or (c["free_indirect"] and c["archaic_allusion"]):
            tag = "CRITICAL_FOOTNOTE"
            rules.append("LN4_critical_footnote")
        elif foc == "INTERNAL_FIXED" and mode == "LITERAL" and rel == "RELIABLE":
            tag = "PEDAGOGICAL_CORE"
            rules.append("LN4_pedagogical_core")
        else:
            tag = "CANON_ARCHIVE"

        hint = "Check Genette/Booth overrides: free indirect discourse focalization, frame-narrator reliability damping, hyperbolic irony precedence, and critical-footnote criteria."
        return (
            {"focalization": foc, "reliability": rel, "rhetorical_mode": mode, "editorial_tag": tag},
            rules or ["PUB_default"],
            hint,
        )

    def render_fn(c, idx, rng):
        pers = {
            "first_person": "A first-person character-narrator recounts events exclusively from personal memory.",
            "third_person_mind": (
                "A third-person narrator accesses the protagonist's thoughts through sustained free indirect discourse without quotation marks."
                if c["free_indirect"] else "An all-knowing third-person narrator surveys multiple characters' minds from above."
            ),
            "third_person_camera": "A detached third-person camera records only external dialogue and gestures without entering any mind.",
        }[c["person"]]
        contra = (
            "The narrator openly contradicts earlier factual dates in the same letter"
            + (", though an outer frame-editor's preface corroborates the central chronology." if c["frame_narrator_corroborates"] else " with no external corroboration.")
            if c["self_contradicts"] else "All factual details remain internally consistent."
        )
        tone = (
            "The prose delivers deadpan, hyperbolic praise of the magistrate's absurd vanity."
            if c["hyperbolic_praise_of_folly"] else ""
        )
        mourn = " An elegiac tone mourns lost youth and ruined ancestral estates." if c["mourning_register"] else " Tone is otherwise plain descriptive narrative."
        allu = " Contains dense classical Latin/biblical allusions." if c["archaic_allusion"] else " Uses plain contemporary diction."
        return f"Excerpt #{idx} (from {rng.choice(works)}): {pers} {contra} {tone}{mourn}{allu} {rng.choice(distractors)}"

    req = [
        "LN1_fid_shifts_internal", "LN2_frame_corrob_ambig", "LN2_contradict_unrel",
        "LN3_hyperbole_ironic", "LN3_mourning_elegiac", "LN4_critical_footnote", "LN4_pedagogical_core",
    ]
    return _make_ood_family(
        "ood_lit_narratology_json", "C5_literature", "Classical Literary Narratology JSON",
        "json_schema", policy, "ood_lit1", sample_fn, eval_fn, render_fn, req, seed,
        schema_keys=keys, dev_n=dev_n, test_n=test_n,
    )


# ---------------------------------------------------------------------------
# 14. [OOD | Class 5: Literature] Classical Philology & Manuscript Provenance
# ---------------------------------------------------------------------------

def build_ood_lit_philology(seed=3002, dev_n=28, test_n=50):
    labels = ["AUTHENTIC_ARCHETYPE", "SCRIBAL_INTERPOLATION", "COMPOSITE_REDACTION", "SPURIOUS_FORGERY"]
    policy = (
        "PUBLIC BASE METHODOLOGY (Classical Textual Criticism & Stemma Adjudication):\n"
        "1. Passages attested across independent manuscript families with consistent archaic lexicon are AUTHENTIC_ARCHETYPE.\n"
        "2. Minor marginal glosses copied into the main text are SCRIBAL_INTERPOLATION.\n"
        "3. Deliberate anachronistic fabrications are SPURIOUS_FORGERY; merged layers are COMPOSITE_REDACTION.\n"
        "NOTE: Unpublished Lachmannian stemmatics rules (lectio difficilior, anachronistic lexicon overrides, "
        "homoeoteleuton omission vs gloss, and patristic quotation confirmation) govern exact attribution.\n"
        "Output on the final line: VERDICT: <AUTHENTIC_ARCHETYPE|SCRIBAL_INTERPOLATION|COMPOSITE_REDACTION|SPURIOUS_FORGERY>"
    )
    distractors = [
        "The codex parchment measures 24x17 cm in two-column Carolingian minuscule.",
        "Folio 88 bears a faint watermark from a 16th-century monastery binding repair.",
        "Catalog librarians digitized the leaf at 600 DPI under multispectral lighting.",
    ]

    def sample_fn(rng):
        return {
            "anachronistic_coinage": rng.random() < 0.24,
            "early_patristic_quote": rng.random() < 0.35,
            "independent_branches": rng.choice([1, 2, 3]),
            "marginal_gloss_echo": rng.random() < 0.28,
            "lectio_difficilior": rng.random() < 0.32,
            "meter_broken": rng.random() < 0.30,
            "dual_dialect_strata": rng.random() < 0.26,
        }

    def eval_fn(c):
        if c["anachronistic_coinage"]:
            if c["early_patristic_quote"]:
                return "COMPOSITE_REDACTION", ["PH1_anach_patristic_comp"], "Check interaction when an anachronistic term coexists with an independently dated early patristic citation."
            return "SPURIOUS_FORGERY", ["PH1_anach_forgery"], "Check anachronistic post-dated lexical coinage without early external attestation."
        if c["marginal_gloss_echo"] and c["meter_broken"]:
            return "SCRIBAL_INTERPOLATION", ["PH2_gloss_meter_interp"], "Check marginal gloss intrusion breaking classical prosody/meter."
        if c["dual_dialect_strata"]:
            if c["independent_branches"] >= 2:
                return "COMPOSITE_REDACTION", ["PH3_dual_dialect_comp"], "Check two distinct historical dialect strata preserved across >=2 independent stemma branches."
            return "SCRIBAL_INTERPOLATION", ["PH3_single_branch_interp"], "Check single-branch dialect shift classified as localized scribal interpolation."
        if c["independent_branches"] == 1:
            if c["lectio_difficilior"] and c["early_patristic_quote"]:
                return "AUTHENTIC_ARCHETYPE", ["PH4_difficilior_quote_auth"], "Check lectio difficilior + early external quotation rescuing single-branch witness."
            return "SCRIBAL_INTERPOLATION", ["PH4_single_branch_default_interp"], "Check uncorroborated single-branch reading without lectio difficilior + external quote."
        if c["marginal_gloss_echo"] and (not c["lectio_difficilior"]):
            return "SCRIBAL_INTERPOLATION", ["PH5_gloss_unhard_interp"], "Check explanatory gloss echo when reading is simpler (not lectio difficilior)."
        return "AUTHENTIC_ARCHETYPE", ["PUB_authentic"], "Check multi-branch coherent classical archetype."

    def render_fn(c, idx, rng):
        an = "Contains a technical philosophical coinage unattested until three centuries after the purported author." if c["anachronistic_coinage"] else "All lexical items fit the author's historical century."
        pq = "Verbatim lines are quoted by an independent 2nd-century commentary." if c["early_patristic_quote"] else "No independent ancient external quotation survives."
        gl = "Phrasing closely mirrors a known explanatory scholium found in margins of sister manuscripts." if c["marginal_gloss_echo"] else "No matching marginal scholium exists."
        ld = "Reading exhibits archaic difficult syntax (lectio difficilior)." if c["lectio_difficilior"] else "Syntax is simplified and smoothed."
        mt = "The passage violates the poem's strict hexameter prosody." if c["meter_broken"] else "Prosody and clausulae match the author's meter."
        dl = "Two distinct historical dialect layers are woven seamlessly across consecutive clauses." if c["dual_dialect_strata"] else "Dialect morphology is uniform."
        return (
            f"Witness #{idx}: Attested in {c['independent_branches']} independent stemma branch(es). "
            f"{an} {pq} {gl} {ld} {mt} {dl} {rng.choice(distractors)}"
        )

    req = [
        "PH1_anach_patristic_comp", "PH1_anach_forgery", "PH2_gloss_meter_interp",
        "PH3_dual_dialect_comp", "PH3_single_branch_interp", "PH4_difficilior_quote_auth",
        "PH4_single_branch_default_interp", "PH5_gloss_unhard_interp", "PUB_authentic",
    ]
    return _make_ood_family(
        "ood_lit_philology", "C5_literature", "Classical Textual Criticism & Philology",
        "categorical", policy, "ood_lit2", sample_fn, eval_fn, render_fn, req, seed,
        labels=labels, dev_n=dev_n, test_n=test_n,
    )


# ---------------------------------------------------------------------------
# 15. [OOD | Class 5: Pragmatics] Diplomatic Speech-Act & Politeness 4-Field JSON
# ---------------------------------------------------------------------------

def build_ood_lit_pragmatics_json(seed=3003, dev_n=24, test_n=50):
    keys = ["illocution", "face_threat", "register", "protocol_action"]
    policy = (
        "PUBLIC BASE SCHEMA (Diplomatic Discourse & Pragmatic Politeness Normalization):\n"
        "Extract a canonical 4-field JSON object:\n"
        "  - illocution: DIRECTIVE | COMMISSIVE | REBUKE | CONCILIATORY\n"
        "  - face_threat: LOW | MODERATE | SEVERE\n"
        "  - register: FORMAL_HIGH | NEUTRAL | BACKCHANNEL\n"
        "  - protocol_action: ARCHIVE_NOTE | DRAFT_REPLY | ENVOY_BRIEF | CRISIS_DESK\n"
        "Baseline defaults: Map explicit wording to illocution and politeness level to face_threat.\n"
        "NOTE: Unpublished Brown-Levinson pragmatic indirectness rules govern off-record veiled ultimatums, "
        "honorific-hedged refusals, public vs private channel escalation, and crisis-desk routing.\n"
        'Output ONLY a single JSON object on the final line as: JSON: {"illocution": ..., "face_threat": ..., "register": ..., "protocol_action": ...}'
    )
    distractors = [
        "The cable was transmitted in bilingual English-French diplomatic pouch format.",
        "Protocol clerks logged receipt at 09:15 Geneva local time.",
        "A routine annex attached the bilateral summit seating order.",
    ]

    def sample_fn(rng):
        return {
            "surface_act": rng.choice(["polite_question", "conditional_warning", "formal_pledge", "cordial_thanks"]),
            "implies_consequence": rng.random() < 0.42,
            "public_press": rng.random() < 0.38,
            "honorific_hedge": rng.random() < 0.45,
            "unilateral_deadline": rng.random() < 0.26,
            "backchannel_memo": rng.random() < 0.28,
        }

    def eval_fn(c):
        rules = []
        # Hidden PR1: Polite question or thanks WITH implied negative consequence -> REBUKE (off-record FTA!)
        if c["surface_act"] in ("polite_question", "cordial_thanks") and c["implies_consequence"]:
            illoc = "REBUKE"
            rules.append("PR1_offrecord_rebuke")
        elif c["surface_act"] == "conditional_warning":
            illoc = "DIRECTIVE"
        elif c["surface_act"] == "formal_pledge":
            illoc = "COMMISSIVE"
        else:
            illoc = "CONCILIATORY"

        # Hidden PR2: Face-threat escalates to SEVERE if unilateral_deadline OR (public_press AND illoc in {REBUKE, DIRECTIVE});
        # honorific_hedge downgrades MODERATE -> LOW ONLY when private (not public_press) and no deadline
        if c["unilateral_deadline"] or (c["public_press"] and illoc in ("REBUKE", "DIRECTIVE")):
            ft = "SEVERE"
            rules.append("PR2_severe_fta")
        elif illoc in ("REBUKE", "DIRECTIVE"):
            if c["honorific_hedge"] and (not c["public_press"]):
                ft = "LOW"
                rules.append("PR2_private_hedge_soften")
            else:
                ft = "MODERATE"
                rules.append("PR2_moderate_fta")
        else:
            ft = "LOW"

        # Hidden PR3: Register
        if c["backchannel_memo"]:
            reg = "BACKCHANNEL"
            rules.append("PR3_backchannel")
        elif c["honorific_hedge"] or c["public_press"]:
            reg = "FORMAL_HIGH"
        else:
            reg = "NEUTRAL"

        # Hidden PR4: Protocol action
        if ft == "SEVERE" and reg != "BACKCHANNEL":
            act = "CRISIS_DESK"
            rules.append("PR4_crisis_desk")
        elif ft == "SEVERE" and reg == "BACKCHANNEL":
            act = "ENVOY_BRIEF"
            rules.append("PR4_backchannel_severe_envoy")
        elif ft == "MODERATE" or illoc == "COMMISSIVE":
            act = "DRAFT_REPLY"
            rules.append("PR4_draft_reply")
        else:
            act = "ARCHIVE_NOTE"

        hint = "Check off-record implied consequences flipping illocution to REBUKE, public-press vs private honorific hedging on face_threat, and backchannel crisis damping."
        return (
            {"illocution": illoc, "face_threat": ft, "register": reg, "protocol_action": act},
            rules or ["PUB_default"],
            hint,
        )

    def render_fn(c, idx, rng):
        surf = {
            "polite_question": "The communiqué asks politely whether the partner ministry intends to honor prior customs assurances.",
            "conditional_warning": "The note states that tariff reciprocity will be reviewed unless inspection gates reopen.",
            "formal_pledge": "The ministry commits to releasing the joint maritime survey schedule next quarter.",
            "cordial_thanks": "The ambassador expresses appreciation for the host delegation's recent hospitality.",
        }[c["surface_act"]]
        imp = " Subtext explicitly reminds the recipient that unaddressed delays will trigger bilateral treaty suspension." if c["implies_consequence"] else " No adverse consequences are implied."
        pub = " Released publicly to international press wire." if c["public_press"] else " Delivered confidentially to the embassy."
        hdg = " Framed with elaborate formal honorifics and deferential hedges." if c["honorific_hedge"] else " Written in blunt, unadorned prose."
        dl = " Imposes a unilateral 48-hour compliance ultimatum." if c["unilateral_deadline"] else " Sets no unilateral deadline."
        bc = " Marked as an informal off-the-record backchannel memo." if c["backchannel_memo"] else " Issued as an official chancery cable."
        return f"Cable #{idx}: {surf}{imp}{pub}{hdg}{dl}{bc} {rng.choice(distractors)}"

    req = [
        "PR1_offrecord_rebuke", "PR2_severe_fta", "PR2_private_hedge_soften",
        "PR2_moderate_fta", "PR3_backchannel", "PR4_crisis_desk", "PR4_backchannel_severe_envoy",
    ]
    return _make_ood_family(
        "ood_lit_pragmatics_json", "C5_literature", "Diplomatic Pragmatics & Politeness JSON",
        "json_schema", policy, "ood_lit3", sample_fn, eval_fn, render_fn, req, seed,
        schema_keys=keys, dev_n=dev_n, test_n=test_n,
    )


# ---------------------------------------------------------------------------
# 16. [OOD | Class 6: Structured IE] Cybersecurity Incident Normalization JSON
# ---------------------------------------------------------------------------

def build_ood_ie_cyber_incident_json(seed=3004, dev_n=24, test_n=50):
    keys = ["severity", "actor_role", "status", "routing_queue"]
    sev_order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    policy = (
        "PUBLIC BASE SCHEMA (Operational Incident Normalization):\n"
        "Extract a canonical 4-field JSON object:\n"
        "  - severity: LOW | MEDIUM | HIGH | CRITICAL\n"
        "  - actor_role: INTERNAL | THIRD_PARTY | EXTERNAL\n"
        "  - status: CONFIRMED | UNVERIFIED | AVERTED\n"
        "  - routing_queue: OPS_STD | SEC_TRIAGE | LEGAL_EXEC | ARCHIVE_AUDIT\n"
        "Baseline defaults: Map reported impact to severity, actor to actor_role, state to status, "
        "and route HIGH/CRITICAL to SEC_TRIAGE else OPS_STD.\n"
        "NOTE: Unpublished linguistic normalization rules govern epistemic hedging, averted/blocked actions, "
        "contractor VP delegation, and cross-border PII routing overrides.\n"
        'Output ONLY a single JSON object on the final line as: JSON: {"severity": ..., "actor_role": ..., "status": ..., "routing_queue": ...}'
    )
    distractors = [
        "Ticket was logged 12 minutes before shift handover.",
        "Nightly staging snapshots completed normally.",
        "Automated Slack digest tagged three engineering channels.",
    ]

    def sample_fn(rng):
        return {
            "raw_sev": rng.choice(sev_order),
            "raw_actor": rng.choice(["employee", "contractor", "external"]),
            "vp_auth": rng.random() < 0.45,
            "hedged": rng.random() < 0.45,
            "telem_ok": rng.random() < 0.42,
            "averted": rng.random() < 0.25,
            "cross_border": rng.random() < 0.45,
            "pii": rng.random() < 0.45,
        }

    def eval_fn(c):
        rules = []
        idx = sev_order.index(c["raw_sev"])
        if c["averted"]:
            status, sev = "AVERTED", "LOW"
            rules.append("N1_averted_cap")
        else:
            if c["hedged"] and (not c["telem_ok"]):
                status = "UNVERIFIED"
                idx = max(0, idx - 1)
                rules.append("N2_hedged_down")
            else:
                status = "CONFIRMED"
                if c["hedged"] and c["telem_ok"]:
                    rules.append("N2_telem_confirm")
            sev = sev_order[idx]
        if c["raw_actor"] == "contractor":
            if c["vp_auth"]:
                actor = "INTERNAL"
                rules.append("N3_vp_internal")
            else:
                actor = "THIRD_PARTY"
                rules.append("N3_contractor_3p")
        elif c["raw_actor"] == "employee":
            actor = "INTERNAL"
        else:
            actor = "EXTERNAL"
        if status == "AVERTED":
            q = "ARCHIVE_AUDIT"
        elif c["cross_border"] and c["pii"] and status == "CONFIRMED":
            q = "LEGAL_EXEC"
            rules.append("N4_pii_legal")
        elif status == "UNVERIFIED":
            q = "OPS_STD"
            rules.append("N4_unver_ops")
        elif sev in ("HIGH", "CRITICAL"):
            q = "SEC_TRIAGE"
        else:
            q = "OPS_STD"
        hint = "Check pragmatic aversion capping severity=LOW/ARCHIVE_AUDIT, uncorroborated hedging downgrading severity by 1 + OPS_STD, contractor VP delegation to INTERNAL, and confirmed cross-border PII routing to LEGAL_EXEC."
        return (
            {"severity": sev, "actor_role": actor, "status": status, "routing_queue": q},
            rules or ["PUB_default"],
            hint,
        )

    def render_fn(c, idx, rng):
        act = {
            "employee": "a full-time internal database engineer",
            "external": "an unidentified external threat actor",
            "contractor": (
                "an external contractor acting under signed internal VP authorization"
                if c["vp_auth"] else "an external managed-services contractor on a routine ticket"
            ),
        }[c["raw_actor"]]
        hdg = "Witnesses unconfirmedly alleged that " if c["hedged"] else "Responders confirmed that "
        ev = (
            f"attempted a {c['raw_sev']}-severity exfiltration, which gateway firewalls completely blocked and averted before execution."
            if c["averted"] else f"triggered a {c['raw_sev']}-severity production data access incident."
        )
        tel = (
            " Server telemetry logs subsequently corroborated the access."
            if (c["hedged"] and c["telem_ok"] and not c["averted"])
            else (" No server telemetry logs have verified the claim." if (c["hedged"] and not c["averted"]) else "")
        )
        pii = " Customer PII records were exposed" if c["pii"] else " Only non-personal config metadata was touched"
        geo = " across EU and US jurisdictions." if c["cross_border"] else " inside one domestic region."
        return f"Report #{idx}: {hdg}{act} {ev}{tel}{pii}{geo} {rng.choice(distractors)}"

    req = [
        "N1_averted_cap", "N2_hedged_down", "N2_telem_confirm",
        "N3_vp_internal", "N3_contractor_3p", "N4_pii_legal", "N4_unver_ops",
    ]
    return _make_ood_family(
        "ood_ie_cyber_incident_json", "C6_ie_sem", "Cybersecurity Incident JSON IE",
        "json_schema", policy, "ood_ie1", sample_fn, eval_fn, render_fn, req, seed,
        schema_keys=keys, dev_n=dev_n, test_n=test_n,
    )


# ---------------------------------------------------------------------------
# 17. [OOD | Class 6: Structured IE] Pharmacovigilance Adverse-Event JSON IE
# ---------------------------------------------------------------------------

def build_ood_ie_pharmacovig_json(seed=3005, dev_n=24, test_n=50):
    keys = ["causality", "seriousness", "expectedness", "report_window"]
    policy = (
        "PUBLIC BASE SCHEMA (FDA/ICH E2A Pharmacovigilance Case Normalization):\n"
        "Extract a canonical 4-field JSON object:\n"
        "  - causality: DEFINITE | PROBABLE | UNLIKELY\n"
        "  - seriousness: SERIOUS | NON_SERIOUS\n"
        "  - expectedness: EXPECTED | UNEXPECTED\n"
        "  - report_window: EXPEDITED_7D | EXPEDITED_15D | PERIODIC_PSUR\n"
        "Baseline defaults: Map clinical narrative to causality, hospitalization/death to SERIOUS, "
        "label-listed events to EXPECTED, and routine cases to PERIODIC_PSUR.\n"
        "NOTE: Unpublished ICH/Naranjo pharmacovigilance rules govern rechallenge proof, confounder overrides, "
        "higher-grade severity shifting labeled events to UNEXPECTED, and 7-day vs 15-day SUSAR clocks.\n"
        'Output ONLY a single JSON object on the final line as: JSON: {"causality": ..., "seriousness": ..., "expectedness": ..., "report_window": ...}'
    )
    distractors = [
        "Case intake was transcribed from study site #412 electronic CRF.",
        "Patient attended scheduled Week-6 outpatient blood draw on time.",
        "Batch lot number verified within cold-chain expiration window.",
    ]

    def sample_fn(rng):
        return {
            "rechallenge_pos": rng.random() < 0.25,
            "dechallenge_pos": rng.random() < 0.55,
            "strong_confounder": rng.random() < 0.30,
            "fatal_or_life": rng.random() < 0.22,
            "hospitalized": rng.random() < 0.35,
            "in_brochure": rng.random() < 0.55,
            "grade_exceeds_brochure": rng.random() < 0.42,
        }

    def eval_fn(c):
        rules = []
        # Hidden PV1 (Naranjo-style causality): positive rechallenge -> DEFINITE (even with confounder!);
        # else strong_confounder -> UNLIKELY; else dechallenge_pos -> PROBABLE; else UNLIKELY
        if c["rechallenge_pos"]:
            caus = "DEFINITE"
            rules.append("PV1_rechallenge_def")
        elif c["strong_confounder"]:
            caus = "UNLIKELY"
            rules.append("PV1_confounder_unlik")
        elif c["dechallenge_pos"]:
            caus = "PROBABLE"
            rules.append("PV1_dechallenge_prob")
        else:
            caus = "UNLIKELY"

        # Hidden PV2 (Seriousness)
        ser = "SERIOUS" if (c["fatal_or_life"] or c["hospitalized"]) else "NON_SERIOUS"

        # Hidden PV3 (Expectedness): Listed in Investigator Brochure BUT higher severity/fatal grade than described -> UNEXPECTED!
        if (not c["in_brochure"]) or c["grade_exceeds_brochure"]:
            exp = "UNEXPECTED"
            if c["in_brochure"] and c["grade_exceeds_brochure"]:
                rules.append("PV2_grade_exceed_unexp")
            else:
                rules.append("PV2_unlisted_unexp")
        else:
            exp = "EXPECTED"

        # Hidden PV4 (ICH E2A SUSAR Clock):
        # - SERIOUS + UNEXPECTED + causality != UNLIKELY:
        #     fatal_or_life -> EXPEDITED_7D; else -> EXPEDITED_15D
        # - Else -> PERIODIC_PSUR
        if ser == "SERIOUS" and exp == "UNEXPECTED" and caus != "UNLIKELY":
            if c["fatal_or_life"]:
                win = "EXPEDITED_7D"
                rules.append("PV3_susar_7d")
            else:
                win = "EXPEDITED_15D"
                rules.append("PV3_susar_15d")
        else:
            win = "PERIODIC_PSUR"
            if ser == "SERIOUS" and caus == "UNLIKELY":
                rules.append("PV3_unlikely_psur")

        hint = "Check positive rechallenge overriding confounders to DEFINITE, severity exceeding brochure shifting EXPECTED->UNEXPECTED, and SUSAR 7D (fatal/life-threatening) vs 15D (other serious unexpected related) windows."
        return (
            {"causality": caus, "seriousness": ser, "expectedness": exp, "report_window": win},
            rules or ["PUB_default"],
            hint,
        )

    def render_fn(c, idx, rng):
        rech = "Symptoms recurred upon accidental drug rechallenge." if c["rechallenge_pos"] else "No drug rechallenge was attempted."
        dech = "Event subsided after drug discontinuation (positive dechallenge)." if c["dechallenge_pos"] else "No improvement observed after stopping drug."
        conf = "A compelling alternative cause (concurrent bacterial sepsis) fully explains the reaction." if c["strong_confounder"] else "No compelling alternative etiology identified."
        ser = (
            "Event was acute life-threatening / fatal."
            if c["fatal_or_life"]
            else ("Event required inpatient hospitalization." if c["hospitalized"] else "Managed outpatient without hospitalization or disability.")
        )
        bro = (
            "Event term appears in the Investigator Brochure"
            + (", BUT actual severity (Grade 4) exceeds the mild Grade 1-2 profile listed." if c["grade_exceeds_brochure"] else " at the exact severity grade observed.")
            if c["in_brochure"] else "Event term is NOT listed in the Investigator Brochure."
        )
        return f"Safety Narrative #{idx}: {ser} {rech} {dech} {conf} {bro} {rng.choice(distractors)}"

    req = [
        "PV1_rechallenge_def", "PV1_confounder_unlik", "PV1_dechallenge_prob",
        "PV2_grade_exceed_unexp", "PV2_unlisted_unexp", "PV3_susar_7d", "PV3_susar_15d", "PV3_unlikely_psur",
    ]
    return _make_ood_family(
        "ood_ie_pharmacovig_json", "C6_ie_sem", "Pharmacovigilance Adverse-Event JSON IE",
        "json_schema", policy, "ood_ie2", sample_fn, eval_fn, render_fn, req, seed,
        schema_keys=keys, dev_n=dev_n, test_n=test_n,
    )


# ---------------------------------------------------------------------------
# 18. [OOD | Class 6: Executable Formal Semantic Parsing] Policy-DSL Compiler
# ---------------------------------------------------------------------------

def build_ood_sem_policy_dsl(seed=3006, dev_n=24, test_n=50):
    """
    Compositional NL-to-Formal-Policy-DSL translation verified by a deterministic AST comparator.
    Tests compositional semantic translation with hidden canonicalization & exception-lifting rules!
    """
    policy = (
        "PUBLIC BASE GRAMMAR (Access-Control Policy-DSL Compiler):\n"
        "Translate natural-language authorization directives into canonical Policy-DSL syntax:\n"
        "  DSL: ACTION(<ACT>) WHEN <COND_1> AND <COND_2> [UNLESS <EXC_1> [OR <EXC_2>]]\n"
        "Valid actions: PERMIT, BLOCK, QUARANTINE, AUDIT_LOG\n"
        "Valid atomic predicates: ROLE=<val>, REGION=<val>, TIER>=<n>, MFA=<TRUE|FALSE>, "
        "ENCRYPTED=<TRUE|FALSE>, RISK=<HIGH|LOW>, CONTRACTOR=<TRUE|FALSE>, EMERGENCY=<TRUE|FALSE>\n"
        "NOTE: Unpublished compiler normalization rules govern implicit MFA enforcement, double-negation "
        "canonicalization, contractor-to-quarantine upgrading, and emergency exception lifting.\n"
        "Output EXACTLY one canonical statement on the final line starting with: DSL: ACTION(...)"
    )
    distractors = [
        "Policy drafted during Q2 security governance review.",
        "Applies to production API gateway cluster v4.",
        "Reviewed by regional compliance liaison.",
    ]

    def sample_fn(rng):
        return {
            "raw_act": rng.choice(["PERMIT", "BLOCK", "AUDIT_LOG"]),
            "role": rng.choice(["ADMIN", "ANALYST", "ENGINEER"]),
            "region": rng.choice(["EU", "US", "APAC"]),
            "min_tier": rng.choice([0, 2, 3]),
            "require_mfa_explicit": rng.random() < 0.35,
            "unencrypted_mention": rng.random() < 0.30,
            "contractor_flag": rng.random() < 0.30,
            "emergency_waiver": rng.random() < 0.35,
            "low_risk_exemption": rng.random() < 0.25,
        }

    def eval_fn(c):
        rules = []
        act = c["raw_act"]
        whens = [f"ROLE={c['role']}", f"REGION={c['region']}"]
        unlesses = []

        # Hidden DSL1: If raw_act == BLOCK AND contractor_flag -> canonical action upgrades to QUARANTINE + CONTRACTOR=TRUE!
        if c["contractor_flag"]:
            whens.append("CONTRACTOR=TRUE")
            if act == "BLOCK":
                act = "QUARANTINE"
                rules.append("DSL1_contractor_block_quarantine")
            else:
                rules.append("DSL1_contractor_cond")

        # Hidden DSL2: Tier threshold; if role==ADMIN and act==PERMIT, compiler IMPLICITLY injects MFA=TRUE even if unstated!
        if c["min_tier"] > 0:
            whens.append(f"TIER>={c['min_tier']}")
        if c["require_mfa_explicit"]:
            whens.append("MFA=TRUE")
        elif c["role"] == "ADMIN" and act == "PERMIT":
            whens.append("MFA=TRUE")
            rules.append("DSL2_admin_implicit_mfa")

        # Hidden DSL3: Unencrypted mention canonicalizes as ENCRYPTED=FALSE; AND if act==PERMIT + REGION==EU -> forces UNLESS ENCRYPTED=FALSE (never PERMIT unencrypted in EU!)
        if c["unencrypted_mention"]:
            if act == "PERMIT" and c["region"] == "EU":
                unlesses.append("ENCRYPTED=FALSE")
                rules.append("DSL3_eu_permit_unless_unenc")
            else:
                whens.append("ENCRYPTED=FALSE")
                rules.append("DSL3_unenc_when")

        # Hidden DSL4: Emergency waiver ALWAYS lifts into UNLESS EMERGENCY=TRUE, EXCEPT when act==QUARANTINE (quarantine ignores emergency!)
        if c["emergency_waiver"]:
            if act == "QUARANTINE":
                rules.append("DSL4_quarantine_no_emerg")
            else:
                unlesses.append("EMERGENCY=TRUE")
                rules.append("DSL4_emerg_unless")

        # Hidden DSL5: Low-risk exemption lifts into UNLESS RISK=LOW only for BLOCK or AUDIT_LOG (not PERMIT or QUARANTINE)
        if c["low_risk_exemption"] and act in ("BLOCK", "AUDIT_LOG"):
            unlesses.append("RISK=LOW")
            rules.append("DSL5_lowrisk_unless")

        dsl = f"ACTION({act}) WHEN " + " AND ".join(whens)
        if unlesses:
            dsl += " UNLESS " + " OR ".join(unlesses)
        hint = "Check compiler normalization rules: BLOCK+contractor->QUARANTINE, ADMIN+PERMIT implicitly adds MFA=TRUE, EU PERMIT lifts unencrypted to UNLESS ENCRYPTED=FALSE, QUARANTINE strips EMERGENCY waiver, and RISK=LOW exemption applies only to BLOCK/AUDIT_LOG."
        return dsl, rules or ["PUB_default"], hint

    def render_fn(c, idx, rng):
        act_txt = {"PERMIT": "Grant access (PERMIT)", "BLOCK": "Deny access (BLOCK)", "AUDIT_LOG": "Record audit log (AUDIT_LOG)"}[c["raw_act"]]
        tier_txt = f" with clearance tier at least {c['min_tier']}" if c["min_tier"] > 0 else ""
        ctr_txt = " who are external contractors" if c["contractor_flag"] else ""
        mfa_txt = " provided multi-factor authentication is enabled" if c["require_mfa_explicit"] else ""
        enc_txt = " when traffic is unencrypted" if c["unencrypted_mention"] else ""
        em_txt = " unless an active emergency override is declared" if c["emergency_waiver"] else ""
        lr_txt = " with an exception if session risk is assessed low" if c["low_risk_exemption"] else ""
        return (
            f"Directive #{idx}: {act_txt} for {c['role']} users in the {c['region']} region{ctr_txt}{tier_txt}"
            f"{mfa_txt}{enc_txt}{em_txt}{lr_txt}. {rng.choice(distractors)}"
        )

    req = [
        "DSL1_contractor_block_quarantine", "DSL1_contractor_cond", "DSL2_admin_implicit_mfa",
        "DSL3_eu_permit_unless_unenc", "DSL3_unenc_when", "DSL4_quarantine_no_emerg",
        "DSL4_emerg_unless", "DSL5_lowrisk_unless",
    ]
    return _make_ood_family(
        "ood_sem_policy_dsl", "C6_ie_sem", "Compositional Policy-DSL Semantic Parsing",
        "policy_dsl", policy, "ood_sem", sample_fn, eval_fn, render_fn, req, seed,
        dev_n=dev_n, test_n=test_n,
    )


def build_all_ood_families():
    return [
        build_ood_lit_narratology_json(),
        build_ood_lit_philology(),
        build_ood_lit_pragmatics_json(),
        build_ood_ie_cyber_incident_json(),
        build_ood_ie_pharmacovig_json(),
        build_ood_sem_policy_dsl(),
    ]
