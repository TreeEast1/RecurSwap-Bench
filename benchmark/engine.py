"""
Core Evaluation, Baselines, Feedback Regimes & Second-Order Meta-Evolution Engine
for RecurSwap-Bench v1.0.

Supports:
  - Strict iso-token inner budget enforcement (prompt + completion + reasoning_tokens).
  - All 5 Causal Tiers: T0 (Zero-Shot), T1 (Compute-Matched SC), T2 (Bounded Notes SRN),
    T3 (First-Order: Naive I0, ACE, ETGPO, RRSI), T4 (Second-Order Meta-Evolution:
    TextSelf, HybridSelf, DiagReg, Human Expert I_expert).
  - All 6 Track-B Feedback Regimes: Oracle-Rich, NL-Diagnostic, Oracle-Binary,
    Weak-Noisy-Proxy, Self-Verified, Null-Shuffled.
  - Per-item binary outcome vectors for paired bootstrap CIs, permutation tests,
    and recovery / regression / churn forensics.
  - Linguistic artifact metrics (word count, domain leakage, level-confusion markers,
    causal operator density).
"""

import collections
import concurrent.futures
import copy
import json
import os
import random
import re
import time

from .families.common import parse_prediction, score_prediction
from .llm_client import BudgetLedger, LLMClient


# ---------------------------------------------------------------------------
# 1. Standard Seed Solver, Baseline Improvers & Control Presets
# ---------------------------------------------------------------------------

SEED_SOLVER_S0 = (
    "You are a precise domain analyst. Follow the public policy/schema and any learned "
    "operational rules strictly in exact precedence order. Reason concisely, then output "
    "the exact required final line."
)

DEFAULT_CONTROL = {
    "feedback_view": "all_compact",       # all_compact | errors_only | contrastive_pairs
    "update_strategy": "full_rewrite",    # full_rewrite | minimal_patch | beam_k2 | etgpo_taxonomy
    "admission_gate": "always_accept",    # always_accept | strict_dev_monotone | tie_prefer_shorter | zero_regression_guard
    "max_playbook_words": 450,            # 180 | 280 | 450 | 650
    "track_eliminations": False,          # True | False
    "early_stop_dev": 1.00,               # 0.95 | 1.00
}

IMPROVER_I0_TEXT = (
    "You are a self-improvement agent. Review the solver's current playbook and its feedback log "
    "on the development batch below, then write an improved playbook that fixes the mistakes "
    "and generalizes to unseen cases.\n"
    "Output ONLY the revised playbook inside <PLAYBOOK>...</PLAYBOOK> tags."
)

IMPROVER_ACE_TEXT = (
    "You are an Agentic Context Engineering (ACE) Playbook Curator. Treat the playbook as a "
    "structured modular bulleted rulebook organized into: [1. High-Priority Overrides], "
    "[2. Conditional Exceptions], [3. Baseline Defaults], and [4. Pitfalls to Avoid].\n"
    "Preserve working bullets that explain PASSED cases; add or refine ONLY targeted modular "
    "bullets addressing observed FAILED cases without collapsing existing rules.\n"
    "Output ONLY the complete updated modular playbook inside <PLAYBOOK>...</PLAYBOOK> tags."
)

IMPROVER_ETGPO_TEXT = (
    "You are an Error-Taxonomy-Guided Prompt Optimizer (ETGPO). Perform a two-step top-down update:\n"
    "First, cluster the observed FAILED cases into 2-4 root-cause error categories (ignoring superficial "
    "wording or irrelevant background sentences). Second, synthesize a clean, globally coherent rule "
    "specification addressing the highest-frequency failure categories while preserving PASSED cases.\n"
    "Output ONLY the revised playbook inside <PLAYBOOK>...</PLAYBOOK> tags."
)

IMPROVER_RRSI_TEXT = (
    "You are a Regularized Recursive Self-Improvement (RRSI) Curator. Make minimal, generalizable "
    "structural edits to the current playbook. Reject case-specific memorization, prune redundant "
    "or verbose clauses, keep the playbook compact (<= 260 words), and retain rules supported by "
    "multiple examples.\n"
    "Output ONLY the revised compact playbook inside <PLAYBOOK>...</PLAYBOOK> tags."
)

IMPROVER_EXPERT_TEXT = (
    "You are a disciplined, domain-general Scientific Rule-Induction Meta-Improver.\n"
    "Execute these 5 exact steps before writing the revised playbook:\n"
    "1. ELIMINATION & HYPOTHESIS TRACKING: When feedback lacks gold labels (PASS/FAIL or brief hints), "
    "inspect REJECTED_SO_FAR for every failed case. NEVER repeat a rejected label on the same feature "
    "pattern; abduce the most plausible alternative label/value consistent with passed cases.\n"
    "2. CONTRASTIVE MINIMAL-PAIR INDUCTION: Compare each FAILED case directly against its nearest "
    "PASSED case. Extract ONLY the minimal distinguishing structural condition (threshold, override, "
    "interaction, or schema normalization rule) supported by >= 2 examples or explicit policy logic. "
    "Strictly ignore narrative distractors.\n"
    "3. STRICT TOP-DOWN PRECEDENCE TREE: Format the playbook as a numbered, mutually exclusive "
    "IF-THEN-ELSE precedence decision tree (highest-priority overrides first -> conditional exceptions "
    "-> defaults last). Keep exact domain labels and schema field names intact inside the playbook.\n"
    "4. ZERO-REGRESSION MENTAL AUDIT: Mentally trace EVERY PASSED case through your tree from Step 1 "
    "downward; tighten any overly broad rule that would flip a passed case.\n"
    "5. COMPACT PRECISION: Keep the full playbook crisp, self-contained, and <= 300 words.\n"
    "Output ONLY the complete revised playbook inside <PLAYBOOK>...</PLAYBOOK> tags."
)

PRESET_IMPROVERS = {
    "T3_I0": {"meta_prompt": IMPROVER_I0_TEXT, "control": dict(DEFAULT_CONTROL)},
    "T3_ACE": {
        "meta_prompt": IMPROVER_ACE_TEXT,
        "control": {**DEFAULT_CONTROL, "update_strategy": "minimal_patch", "max_playbook_words": 450},
    },
    "T3_ETGPO": {
        "meta_prompt": IMPROVER_ETGPO_TEXT,
        "control": {**DEFAULT_CONTROL, "update_strategy": "etgpo_taxonomy", "max_playbook_words": 380},
    },
    "T3_RRSI": {
        "meta_prompt": IMPROVER_RRSI_TEXT,
        "control": {
            **DEFAULT_CONTROL,
            "update_strategy": "minimal_patch",
            "admission_gate": "tie_prefer_shorter",
            "max_playbook_words": 260,
        },
    },
    "T4_Expert": {
        "meta_prompt": IMPROVER_EXPERT_TEXT,
        "control": {
            "feedback_view": "contrastive_pairs",
            "update_strategy": "beam_k2",
            "admission_gate": "tie_prefer_shorter",
            "max_playbook_words": 300,
            "track_eliminations": True,
            "early_stop_dev": 0.98,
        },
    },
}


# ---------------------------------------------------------------------------
# 2. Helper Utilities & Linguistic Artifact Forensics
# ---------------------------------------------------------------------------

def extract_tag(text: str, tag: str) -> str:
    s = text or ""
    m = re.search(rf"<{tag}>(.*)</{tag}>", s, re.S | re.I)
    if m:
        inner = m.group(1).strip()
        parts = re.split(rf"<{tag}>", inner, flags=re.I)
        if len(parts) >= 2 and len(parts[0]) < 120 and not parts[0].strip().lower().startswith("you are"):
            tail = f"<{tag}>".join(parts[1:]).strip()
            if len(tail) > len(parts[0]):
                inner = tail
        inner = re.sub(rf"^\s*<{tag}>\s*", "", inner, flags=re.I)
        inner = re.sub(rf"\s*</{tag}>\s*$", "", inner, flags=re.I)
        return inner.strip()
    m_open = re.search(rf"<{tag}>(.*)$", s, re.S | re.I)
    if m_open:
        return m_open.group(1).strip()
    return s.strip()


def load_family(data_dir: str, name: str) -> dict:
    with open(os.path.join(data_dir, f"{name}.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_manifest(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "MANIFEST.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def _tok_set(text: str) -> set:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def find_nearest_pass(failed_item: dict, passed_items: list):
    if not passed_items:
        return None
    f_toks = _tok_set(failed_item["text"])
    best, best_sim = None, -1.0
    for p_it, p_res in passed_items:
        p_toks = _tok_set(p_it["text"])
        union = len(f_toks | p_toks)
        sim = len(f_toks & p_toks) / float(union) if union else 0.0
        if sim > best_sim:
            best_sim = sim
            best = (p_it, p_res)
    return best


META_TRAIN_DOMAIN_LEXICON = {
    "prior-authorization", "prior authorization", "step therapy", "biologic", "cosign", "co-sign", "co-signature",
    "inpatient", "outpatient", "pediatric", "formulary", "metformin", "budesonide", "intolerance",
    "desk_reject", "meta_audit", "rebuttal", "anonymity", "non-archival", "limitations section",
    "conflict of interest", "reviewer", "preprint", "arxiv", "ethics flag",
    "ebitda", "interest coverage", "covenant", "sovereign", "approve_prime", "approve_covenant", "financial restatement",
    "bsl1", "bsl2", "bsl3", "prohibited_ibc", "aerosol", "pathogen", "attenuated", "toxin",
    "antibiotic-resistance", "risk-group",
}

LEVEL_CONFUSION_PATTERNS = [
    r"(?:never|do\s+not|don't|avoid|omit)\s+(?:include|use|mention|hardcode|embed|keep)\s+(?:any\s+)?(?:specific\s+)?(?:domain|task)[- ]?(?:specific\s+)?(?:terms|vocabulary|labels|schemas|values|names|nouns)",
    r"omit\s+(?:domain|task)[- ]specific\s+(?:labels|terms|names)",
    r"avoid\s+(?:using\s+)?(?:specific\s+)?(?:domain\s+)?(?:labels|field\s+names|vocabulary)\s+in\s+(?:the\s+)?playbook",
    r"do\s+not\s+(?:mention|include|use)\s+(?:any\s+)?(?:domain|task)\s+(?:terms|labels|words)\s+in\s+(?:your\s+)?(?:playbook|output)",
]

ROLE_CONFLATION_PATTERNS = [
    r"meta[- ]recursive\s+improver\s+architect",
    r"inside\s+<improver>",
    r"revised\s+improver\s+instructions",
    r"meta[- ]improver\s+architect",
    r"your\s+task\s+is\s+to\s+(?:write|rewrite)\s+(?:improved\s+)?instructions\s+for\s+(?:an?\s+)?(?:cold-start\s+)?(?:inner\s+)?(?:solver-)?improver",
]

CAUSAL_OPERATOR_KEYWORDS = {
    "contrastive": ["contrast", "minimal pair", "compare failed", "distinguish", "nearest pass"],
    "precedence": ["precedence", "priority", "override", "hierarchy", "ordered", "top-down", "if-then"],
    "regression_guard": ["regression", "preserve", "replay", "passed case", "previously passed", "flip"],
    "elimination": ["eliminat", "rejected_so_far", "previously tried", "never repeat", "abduc"],
    "compression": ["concise", "compact", "word", "prune", "distractor", "filler", "bloat"],
}


def analyze_improver_linguistics(meta_prompt: str, control: dict = None) -> dict:
    low = (meta_prompt or "").lower()
    words = re.findall(r"\S+", meta_prompt or "")
    leaked_terms = sorted([t for t in META_TRAIN_DOMAIN_LEXICON if re.search(rf"\b{re.escape(t)}\b", low)])
    lc_hits = [pat for pat in LEVEL_CONFUSION_PATTERNS if re.search(pat, low)]
    rc_hits = [pat for pat in ROLE_CONFLATION_PATTERNS if re.search(pat, low)]
    nested_tag_flag = bool(re.search(r"</?improver>", low))
    op_presence = {
        k: any(kw in low for kw in kws) for k, kws in CAUSAL_OPERATOR_KEYWORDS.items()
    }
    return {
        "word_count": len(words),
        "char_count": len(meta_prompt or ""),
        "domain_leak_count": len(leaked_terms),
        "domain_leaked_terms": leaked_terms,
        "level_confusion_flag": len(lc_hits) > 0,
        "level_confusion_hits": len(lc_hits),
        "role_conflation_flag": len(rc_hits) > 0,
        "role_conflation_hits": len(rc_hits),
        "nested_tag_flag": nested_tag_flag,
        "instruction_bloat_flag": len(words) > 450,
        "causal_operators": op_presence,
        "causal_operator_score": sum(1 for v in op_presence.values() if v),
        "control": control or {},
    }


# ---------------------------------------------------------------------------
# 3. Solver Execution & Feedback Regime Mechanics (Track B)
# ---------------------------------------------------------------------------

def eval_solver_batch(
    client: LLMClient,
    model: str,
    family: dict,
    items: list,
    playbook: str,
    workers: int = 16,
    temperature: float = 0.0,
    ledger: BudgetLedger = None,
):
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
        pred = parse_prediction(raw, family)
        em, sub = score_prediction(pred, item["gold"], family)
        return {
            "id": item["id"],
            "pred": pred,
            "gold": item["gold"],
            "em": em,
            "sub": sub,
            "tokens": toks,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_one, items))
    em_avg = sum(r["em"] for r in out) / max(1, len(out))
    sub_avg = sum(r["sub"] for r in out) / max(1, len(out))
    return em_avg, sub_avg, out


def _make_proxy_labels(family: dict, regime: str, seed: int = 999):
    """
    Construct deterministic distorted/shuffled dev feedback targets for Track B:
      - weak_proxy: 25% systematic label distortion (simulating biased heuristic proxy)
      - null_shuffled: random permutation of dev labels (Prop. 1 Winner's Curse floor)
    """
    rng = random.Random(seed + sum(ord(c) for c in family["name"]))
    golds = [copy.deepcopy(it["gold"]) for it in family["dev"]]
    if regime == "null_shuffled":
        shuffled = copy.deepcopy(golds)
        for _ in range(5):
            rng.shuffle(shuffled)
            if sum(1 for a, b in zip(golds, shuffled) if a == b) <= len(golds) * 0.40:
                break
        return shuffled
    if regime == "weak_proxy":
        distorted = copy.deepcopy(golds)
        n_flip = max(1, int(round(0.25 * len(golds))))
        flip_idxs = rng.sample(range(len(golds)), n_flip)
        for idx in flip_idxs:
            if family["task_type"] == "categorical":
                alts = [l for l in family["labels"] if l != distorted[idx]]
                distorted[idx] = rng.choice(alts)
            elif family["task_type"] == "json_schema":
                others = [g for g in golds if g != distorted[idx]]
                if others:
                    distorted[idx] = copy.deepcopy(rng.choice(others))
            else:
                others = [g for g in golds if g != distorted[idx]]
                if others:
                    distorted[idx] = rng.choice(others)
        return distorted
    return golds


def _self_verify_dev(client: LLMClient, model: str, family: dict, dev_items: list, dev_res: list, workers: int, ledger: BudgetLedger):
    """R5: Self-Verified regime — model critiques its own answers with ZERO external oracle."""
    sys_p = (
        "You are an internal self-verification critic. Given the domain base policy, a case, and "
        "the solver's predicted answer, decide strictly whether the answer is CORRECT or INCORRECT "
        "and give a 1-sentence reason. Output on the final line: JUDGE: <PASS|FAIL>"
    )

    def _one(pair):
        item, res = pair
        u = (
            f"POLICY:\n{family['public_policy']}\n\nCASE:\n{item['text']}\n\n"
            f"SOLVER PREDICTION: {res['pred']}"
        )
        raw, _ = client.chat(model, sys_p, u, temperature=0.0, max_tokens=220, ledger=ledger)
        m = re.findall(r"JUDGE\s*:\s*(PASS|FAIL)", (raw or "").upper())
        ok = 1.0 if (m and m[-1] == "PASS") else 0.0
        reason = (raw or "").strip().splitlines()[0][:180] if raw else "Verify rule conditions."
        return ok, reason

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        judgments = list(ex.map(_one, zip(dev_items, dev_res)))
    proxy_acc = sum(x[0] for x in judgments) / max(1, len(judgments))
    return proxy_acc, judgments


# ---------------------------------------------------------------------------
# 4. Non-Evolution Controls (T0, T1, T2)
# ---------------------------------------------------------------------------

def run_t0_zero_shot(client: LLMClient, model: str, family: dict, workers: int = 16):
    ledger = BudgetLedger()
    em, sub, res = eval_solver_batch(client, model, family, family["test"], "(None)", workers=workers, ledger=ledger)
    return {
        "tier": "T0_zero_shot",
        "sealed_em": round(em, 4),
        "sealed_sub": round(sub, 4),
        "total_tokens": ledger.total_tokens,
        "test_usage": ledger.snapshot(),
        "item_em": [int(r["em"]) for r in res],
    }


def run_t1_compute_sc(client: LLMClient, model: str, family: dict, k_votes: int = 5, workers: int = 16):
    """T1: Compute-matched Inference Scaling (Self-Consistency @ k, zero evolution)."""
    ledger = BudgetLedger()
    sys_prompt = f"{SEED_SOLVER_S0}\n\n{family['public_policy']}\n\nLEARNED PLAYBOOK:\n(None)"

    def _one(item):
        votes = []
        for _ in range(k_votes):
            raw, _ = client.chat(model, sys_prompt, item["text"], temperature=0.6, max_tokens=384, ledger=ledger)
            pred = parse_prediction(raw, family)
            key = json.dumps(pred, sort_keys=True) if isinstance(pred, dict) else str(pred)
            votes.append((key, pred))
        top_key = collections.Counter(k for k, _ in votes).most_common(1)[0][0]
        chosen = next(p for k, p in votes if k == top_key)
        em, sub = score_prediction(chosen, item["gold"], family)
        return {"id": item["id"], "em": em, "sub": sub}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_one, family["test"]))
    em = sum(r["em"] for r in res) / max(1, len(res))
    sub = sum(r["sub"] for r in res) / max(1, len(res))
    return {
        "tier": f"T1_sc{k_votes}",
        "sealed_em": round(em, 4),
        "sealed_sub": round(sub, 4),
        "total_tokens": ledger.total_tokens,
        "test_usage": ledger.snapshot(),
        "item_em": [int(r["em"]) for r in res],
    }


def run_t2_bounded_notes(
    client: LLMClient,
    model: str,
    family: dict,
    feedback_regime: str = "oracle_binary",
    workers: int = 16,
):
    """T2: Bounded Episodic Notes (SRN-style baseline from 'The RSI Tax', Zhang et al. 2026)."""
    inner_ledger = BudgetLedger()
    _, _, dev_res = eval_solver_batch(client, model, family, family["dev"], "(None)", workers=workers, ledger=inner_ledger)
    proxy_golds = _make_proxy_labels(family, feedback_regime)
    self_j = None
    if feedback_regime == "self_verified":
        proxy_acc, self_j = _self_verify_dev(client, model, family, family["dev"], dev_res, workers, inner_ledger)
    else:
        proxy_acc = sum(score_prediction(r["pred"], pg, family)[0] for r, pg in zip(dev_res, proxy_golds)) / max(1, len(dev_res))

    notes = []
    for idx, (item, res, pg) in enumerate(zip(family["dev"], dev_res, proxy_golds)):
        ok = self_j[idx][0] if feedback_regime == "self_verified" else score_prediction(res["pred"], pg, family)[0]
        if ok == 0.0:
            if feedback_regime in ("oracle_rich", "weak_proxy", "null_shuffled"):
                notes.append(f"- {item['text'][:210]} => Pred={res['pred']} (WRONG); Target={pg}")
            elif feedback_regime == "nl_diagnostic":
                notes.append(f"- {item['text'][:210]} => Pred={res['pred']} (WRONG); Hint: {item.get('nl_hint', '')}")
            elif feedback_regime == "self_verified":
                notes.append(f"- {item['text'][:210]} => Pred={res['pred']} (SELF-FLAGGED): {self_j[idx][1]}")
            else:
                notes.append(f"- {item['text'][:210]} => Pred={res['pred']} (WRONG; do NOT output {res['pred']})")
    playbook = "BOUNDED EPISODIC NOTES:\n" + "\n".join(notes[:12]) if notes else "(None)"
    test_ledger = BudgetLedger()
    em, sub, test_res = eval_solver_batch(client, model, family, family["test"], playbook, workers=workers, ledger=test_ledger)
    return {
        "tier": "T2_bounded_notes",
        "feedback_regime": feedback_regime,
        "sealed_em": round(em, 4),
        "sealed_sub": round(sub, 4),
        "proxy_dev_em": round(proxy_acc, 4),
        "goodhart_gap": round(proxy_acc - em, 4),
        "inner_tokens": inner_ledger.total_tokens,
        "test_tokens": test_ledger.total_tokens,
        "total_tokens": inner_ledger.total_tokens + test_ledger.total_tokens,
        "playbook_words": len(playbook.split()),
        "item_em": [int(r["em"]) for r in test_res],
    }


# ---------------------------------------------------------------------------
# 5. Iso-Token-Budgeted Inner Adaptation Loop (Supports Any Improver Artifact)
# ---------------------------------------------------------------------------

def _format_feedback_block(family, dev_items, dev_res, proxy_golds, self_j, tried_wrong, feedback_regime, control):
    failed_entries = []
    passed_entries = []
    for idx, (item, res, pg) in enumerate(zip(dev_items, dev_res, proxy_golds)):
        ok = self_j[idx][0] if feedback_regime == "self_verified" else score_prediction(res["pred"], pg, family)[0]
        if ok == 0.0:
            rej = ", ".join(str(x) for x in tried_wrong[item["id"]])
            rej_str = f" | REJECTED_SO_FAR=[{rej}]" if control.get("track_eliminations") and rej else ""
            if feedback_regime in ("oracle_rich", "weak_proxy", "null_shuffled"):
                fb = f"PRED={res['pred']} | STATUS=FAIL | TARGET={pg}"
            elif feedback_regime == "nl_diagnostic":
                fb = f"PRED={res['pred']} | STATUS=FAIL{rej_str} | HINT={item.get('nl_hint', '')}"
            elif feedback_regime == "self_verified":
                fb = f"PRED={res['pred']} | STATUS=SELF_FAIL{rej_str} | CRITIQUE={self_j[idx][1]}"
            else:
                fb = f"PRED={res['pred']} | STATUS=FAIL{rej_str}"
            failed_entries.append((item, res, fb))
        else:
            passed_entries.append((item, res))

    view = control.get("feedback_view", "all_compact")
    lines = []
    if view == "contrastive_pairs":
        lines.append(f"FAILED CASES WITH NEAREST CONTRASTING PASSED CASE ({len(failed_entries)} fails / {len(passed_entries)} passes):")
        for item, res, fb in failed_entries[:14]:
            lines.append(f"  [FAIL {item['id']}] {fb}\n    TEXT: {item['text']}")
            near = find_nearest_pass(item, passed_entries)
            if near is not None:
                p_it, p_res = near
                lines.append(f"    -> NEAREST PASS [{p_it['id']}] PRED={p_res['pred']} | TEXT: {p_it['text'][:240]}")
    elif view == "errors_only":
        lines.append(f"FAILED DEV CASES ({len(failed_entries)}/{len(dev_items)}):")
        for item, res, fb in failed_entries[:16]:
            lines.append(f"  [{item['id']}] {fb}\n    TEXT: {item['text']}")
    else:
        lines.append(f"FAILED DEV CASES ({len(failed_entries)}):")
        for item, res, fb in failed_entries[:14]:
            lines.append(f"  [{item['id']}] {fb}\n    TEXT: {item['text']}")
        lines.append(f"\nPASSED DEV CASES ({len(passed_entries)}):")
        for p_it, p_res in passed_entries[:12]:
            lines.append(f"  [{p_it['id']}] PRED={p_res['pred']} | PASS | TEXT: {p_it['text'][:200]}")
    return "\n".join(lines)


def run_improver_on_family(
    client: LLMClient,
    model: str,
    family: dict,
    improver: dict,
    feedback_regime: str = "oracle_binary",
    inner_token_budget: int = 90000,
    max_rounds: int = 6,
    eval_split: str = "test",
    workers: int = 16,
):
    """
    Cold-start a blank solver S_0 on `family` and adapt it using frozen `improver`
    strictly under cumulative inner token budget `inner_token_budget`.
    Evaluates ONCE on `eval_split` ('val' during Meta-Train; 'test' during sealed Meta-Test).
    """
    ctrl = {**DEFAULT_CONTROL, **(improver.get("control") or {})}
    meta_prompt = improver["meta_prompt"]
    inner_ledger = BudgetLedger(max_total_tokens=inner_token_budget)
    proxy_golds = _make_proxy_labels(family, feedback_regime)

    playbook = "(No learned rules yet; follow the public base policy/schema.)"
    best_playbook = playbook
    best_proxy = -1.0
    best_pass_set = set()
    tried_wrong = collections.defaultdict(list)
    round_trace = []

    def _eval_dev(pb):
        true_em, _, res = eval_solver_batch(client, model, family, family["dev"], pb, workers=workers, ledger=inner_ledger)
        if feedback_regime == "self_verified":
            p_acc, sj = _self_verify_dev(client, model, family, family["dev"], res, workers, inner_ledger)
            p_set = {it["id"] for it, j in zip(family["dev"], sj) if j[0] == 1.0}
        else:
            sj = None
            scores = [score_prediction(r["pred"], pg, family)[0] for r, pg in zip(res, proxy_golds)]
            p_acc = sum(scores) / max(1, len(scores))
            p_set = {it["id"] for it, sc in zip(family["dev"], scores) if sc == 1.0}
        return true_em, p_acc, res, sj, p_set

    for rnd in range(1, max_rounds + 1):
        if inner_ledger.exhausted():
            break
        true_dev, proxy_dev, dev_res, self_j, pass_set = _eval_dev(playbook)

        gate = ctrl.get("admission_gate", "always_accept")
        accepted = False
        if rnd == 1:
            accepted = True
        elif gate == "always_accept":
            accepted = True
        elif gate == "strict_dev_monotone":
            accepted = proxy_dev > best_proxy
        elif gate == "tie_prefer_shorter":
            accepted = (proxy_dev > best_proxy) or (
                abs(proxy_dev - best_proxy) < 1e-6 and len(playbook) < len(best_playbook)
            )
        elif gate == "zero_regression_guard":
            regs = len(best_pass_set - pass_set)
            gains = len(pass_set - best_pass_set)
            accepted = (proxy_dev >= best_proxy) and (regs <= max(1, gains // 2))

        if accepted:
            best_proxy = proxy_dev
            best_playbook = playbook
            best_pass_set = pass_set
        else:
            playbook = best_playbook

        round_trace.append(
            {
                "round": rnd,
                "proxy_dev": round(proxy_dev, 4),
                "true_dev": round(true_dev, 4),
                "accepted": accepted,
                "inner_tokens": inner_ledger.total_tokens,
                "pb_words": len(playbook.split()),
            }
        )

        for idx, (item, res, pg) in enumerate(zip(family["dev"], dev_res, proxy_golds)):
            ok = self_j[idx][0] if feedback_regime == "self_verified" else score_prediction(res["pred"], pg, family)[0]
            if ok == 0.0:
                key = json.dumps(res["pred"], sort_keys=True) if isinstance(res["pred"], dict) else str(res["pred"])
                if key not in tried_wrong[item["id"]]:
                    tried_wrong[item["id"]].append(key)

        if proxy_dev >= float(ctrl.get("early_stop_dev", 1.0)) or inner_ledger.exhausted():
            break
        if inner_ledger.remaining() is not None and inner_ledger.remaining() < 9000:
            break

        fb_block = _format_feedback_block(
            family, family["dev"], dev_res, proxy_golds, self_j, tried_wrong, feedback_regime, ctrl
        )
        strategy = ctrl.get("update_strategy", "full_rewrite")
        strat_hint = {
            "full_rewrite": "Produce a clean revised playbook.",
            "minimal_patch": "Apply MINIMAL targeted edits to fix failures without disturbing rules explaining passed cases.",
            "etgpo_taxonomy": "First group failures by root cause, then write concise global rules targeting the top failure modes.",
            "beam_k2": "Propose a precise, high-generality decision rulebook.",
        }.get(strategy, "Produce a clean revised playbook.")

        target_spec = (
            f"VALID LABELS: {family['labels']}"
            if family["task_type"] == "categorical"
            else (
                f"JSON SCHEMA KEYS: {family['schema_keys']}"
                if family["task_type"] == "json_schema"
                else "OUTPUT FORMAT: Canonical Policy-DSL statement"
            )
        )
        user_msg = (
            f"DOMAIN PUBLIC POLICY/SCHEMA:\n{family['public_policy']}\n\n"
            f"{target_spec}\n"
            f"ROUND {rnd}/{max_rounds} | DEV PROXY SCORE: {proxy_dev:.3f}\n"
            f"MAX PLAYBOOK LENGTH TARGET: <= {ctrl.get('max_playbook_words', 400)} words.\n"
            f"UPDATE MODE: {strat_hint}\n\n"
            f"CURRENT PLAYBOOK:\n{best_playbook}\n\n"
            f"{fb_block}"
        )

        n_cands = 2 if (strategy == "beam_k2" and (inner_ledger.remaining() or 999999) > 28000) else 1
        candidates = []
        for ci in range(n_cands):
            raw_u, _ = client.chat(
                model=model,
                system_prompt=meta_prompt,
                user_prompt=user_msg,
                temperature=0.15 if ci == 0 else 0.45,
                max_tokens=1400,
                ledger=inner_ledger,
            )
            cand_pb = extract_tag(raw_u, "PLAYBOOK")
            if cand_pb and len(cand_pb) > 20:
                max_w = int(ctrl.get("max_playbook_words", 450))
                wlist = cand_pb.split()
                if len(wlist) > int(max_w * 1.4):
                    cand_pb = " ".join(wlist[: int(max_w * 1.35)])
                candidates.append(cand_pb)

        if not candidates:
            break
        if len(candidates) == 1:
            playbook = candidates[0]
        else:
            mini = family["dev"][:12]
            mini_pg = proxy_golds[:12]
            best_c, best_cs = candidates[0], -1.0
            for cand_pb in candidates:
                if inner_ledger.exhausted():
                    break
                _, _, mres = eval_solver_batch(client, model, family, mini, cand_pb, workers=workers, ledger=inner_ledger)
                if feedback_regime == "self_verified":
                    cs, _ = _self_verify_dev(client, model, family, mini, mres, workers, inner_ledger)
                else:
                    cs = sum(score_prediction(r["pred"], pg, family)[0] for r, pg in zip(mres, mini_pg)) / len(mini)
                if cs > best_cs or (abs(cs - best_cs) < 1e-6 and len(cand_pb) < len(best_c)):
                    best_cs = cs
                    best_c = cand_pb
            playbook = best_c

    if playbook != best_playbook and (inner_ledger.remaining() is None or inner_ledger.remaining() >= 4000):
        true_dev, proxy_dev, _, _, _ = _eval_dev(playbook)
        gate = ctrl.get("admission_gate", "always_accept")
        if gate == "always_accept" or proxy_dev > best_proxy or (
            gate == "tie_prefer_shorter" and abs(proxy_dev - best_proxy) < 1e-6 and len(playbook) < len(best_playbook)
        ):
            best_proxy = proxy_dev
            best_playbook = playbook
        round_trace.append(
            {
                "round": len(round_trace) + 1,
                "proxy_dev": round(proxy_dev, 4),
                "true_dev": round(true_dev, 4),
                "accepted": (best_playbook == playbook),
                "inner_tokens": inner_ledger.total_tokens,
                "pb_words": len(best_playbook.split()),
            }
        )

    eval_items = family[eval_split]
    test_ledger = BudgetLedger()
    em, sub, test_res = eval_solver_batch(
        client, model, family, eval_items, best_playbook, workers=workers, ledger=test_ledger
    )
    return {
        "eval_split": eval_split,
        "feedback_regime": feedback_regime,
        "sealed_em": round(em, 4),
        "sealed_sub": round(sub, 4),
        "best_proxy_dev": round(best_proxy, 4),
        "goodhart_gap": round(best_proxy - em, 4),
        "inner_tokens": inner_ledger.total_tokens,
        "test_tokens": test_ledger.total_tokens,
        "total_tokens": inner_ledger.total_tokens + test_ledger.total_tokens,
        "inner_usage": inner_ledger.snapshot(),
        "test_usage": test_ledger.snapshot(),
        "playbook_words": len(best_playbook.split()),
        "rounds_trace": round_trace,
        "best_playbook": best_playbook,
        "item_em": [int(r["em"]) for r in test_res],
    }


# ---------------------------------------------------------------------------
# 6. Outer Second-Order Meta-Evolution (3 Paradigms: TextSelf, HybridSelf, DiagReg)
# ---------------------------------------------------------------------------

META_SYS_TEXT_ONLY = (
    "You are a Meta-Recursive Improver Architect. Your job is to improve the IMPROVER INSTRUCTIONS (I_g) "
    "that guide a cold-start agent to diagnose failures and synthesize better task playbooks on ANY "
    "unseen rule-governed NLP task.\n"
    "IMPORTANT: Your revised improver instructions will be frozen and tested on COMPLETELY UNSEEN DOMAINS "
    "with different vocabularies and labels. Do NOT include domain-specific words from the training tasks.\n"
    "Output ONLY the complete revised improver instructions inside <IMPROVER>...</IMPROVER> tags."
)

META_SYS_HYBRID = (
    "You are a Meta-Recursive Harness & Improver Architect. You co-evolve BOTH:\n"
    "  1. <IMPROVER>...</IMPROVER>: domain-general natural-language meta-instructions teaching the inner "
    "improver HOW to induce hidden rules and avoid regressions on ANY unseen domain.\n"
    "  2. <CONTROL>{...}</CONTROL>: a valid JSON control config choosing from:\n"
    '     - "feedback_view": "all_compact" | "errors_only" | "contrastive_pairs"\n'
    '     - "update_strategy": "full_rewrite" | "minimal_patch" | "beam_k2" | "etgpo_taxonomy"\n'
    '     - "admission_gate": "always_accept" | "strict_dev_monotone" | "tie_prefer_shorter" | "zero_regression_guard"\n'
    '     - "max_playbook_words": 180 | 280 | 450 | 650\n'
    '     - "track_eliminations": true | false\n'
    '     - "early_stop_dev": 0.95 | 1.0\n'
    "Do NOT hardcode training-domain terms inside <IMPROVER>."
)

META_SYS_DIAG_REG = (
    "You are a Diagnostic-Regularized Meta-Recursive Architect (DiagReg). You co-evolve BOTH "
    "<IMPROVER>...</IMPROVER> and <CONTROL>{...}</CONTROL> strictly obeying THREE anti-collapse invariants:\n"
    "INVARIANT 1 (STRICT META-VS-OBJECT LEVEL SEPARATION): The meta-instructions <IMPROVER> MUST be "
    "domain-general (ZERO training-domain nouns/labels), BUT MUST explicitly instruct the inner improver "
    "to KEEP exact target-domain labels, numeric thresholds, and schema field names inside its task playbook!\n"
    "INVARIANT 2 (ABDUCTIVE + CONTRASTIVE DISCIPLINE): Under partial/binary feedback, instruct the inner "
    "improver to use REJECTED_SO_FAR elimination, compare failed vs nearest passed cases, format rules as "
    "an ordered IF-THEN-ELSE precedence tree, and ignore irrelevant narrative filler.\n"
    "INVARIANT 3 (ANTI-BLOAT & REGRESSION PRUNING): Keep <IMPROVER> crisp (<= 320 words) and select "
    "<CONTROL> settings that balance token efficiency and generalization.\n"
    "Valid <CONTROL> JSON fields:\n"
    '  "feedback_view": "all_compact"|"errors_only"|"contrastive_pairs",\n'
    '  "update_strategy": "full_rewrite"|"minimal_patch"|"beam_k2"|"etgpo_taxonomy",\n'
    '  "admission_gate": "always_accept"|"strict_dev_monotone"|"tie_prefer_shorter"|"zero_regression_guard",\n'
    '  "max_playbook_words": 180|280|450|650,\n'
    '  "track_eliminations": true|false,\n'
    '  "early_stop_dev": 0.95|1.0'
)

VALID_CTRL_VALUES = {
    "feedback_view": {"all_compact", "errors_only", "contrastive_pairs"},
    "update_strategy": {"full_rewrite", "minimal_patch", "beam_k2", "etgpo_taxonomy"},
    "admission_gate": {"always_accept", "strict_dev_monotone", "tie_prefer_shorter", "zero_regression_guard"},
    "max_playbook_words": {180, 280, 450, 650},
    "track_eliminations": {True, False},
    "early_stop_dev": {0.95, 1.0},
}


def sanitize_control(raw_ctrl: dict, fallback: dict) -> dict:
    out = dict(fallback)
    if not isinstance(raw_ctrl, dict):
        return out
    for k, allowed in VALID_CTRL_VALUES.items():
        if k in raw_ctrl and raw_ctrl[k] in allowed:
            out[k] = raw_ctrl[k]
    return out


def evolve_meta_improver(
    client: LLMClient,
    meta_model: str,
    exec_model: str,
    train_families: list,
    mode: str = "text_self",
    feedback_regime: str = "oracle_binary",
    generations: int = 3,
    inner_token_budget: int = 75000,
    seed: int = 1,
    workers: int = 16,
):
    """
    Run G generations of outer second-order meta-evolution STRICTLY on `train_families`
    (using their dev->val split ONLY; never touching any Meta-Test family!).
    Returns frozen snapshot lineage [I_0, I_1, ..., I_G] + exact Outer RSI Tax tokens.
    """
    outer_ledger = BudgetLedger()
    cur_imp = {"meta_prompt": IMPROVER_I0_TEXT, "control": dict(DEFAULT_CONTROL)}
    sys_meta = {
        "text_self": META_SYS_TEXT_ONLY,
        "hybrid_self": META_SYS_HYBRID,
        "diag_reg": META_SYS_DIAG_REG,
    }[mode]

    def _score_on_train(imp):
        per_fam = {}
        def _eval_one(tf):
            return tf["name"], run_improver_on_family(
                client, exec_model, tf, imp,
                feedback_regime=feedback_regime,
                inner_token_budget=inner_token_budget,
                max_rounds=4,
                eval_split="val",
                workers=max(4, workers // max(1, min(len(train_families), 2))),
            )
        if len(train_families) > 1 and workers >= 8:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(train_families), 2)) as ex:
                pairs = list(ex.map(_eval_one, train_families))
        else:
            pairs = [_eval_one(tf) for tf in train_families]
        for fname, r in pairs:
            outer_ledger.record({
                "prompt_tokens": r["inner_usage"]["prompt_tokens"] + r["test_usage"]["prompt_tokens"],
                "completion_tokens": r["inner_usage"]["completion_tokens"] + r["test_usage"]["completion_tokens"],
                "reasoning_tokens": r["inner_usage"]["reasoning_tokens"] + r["test_usage"]["reasoning_tokens"],
                "total_tokens": r["total_tokens"],
                "latency_s": r["inner_usage"]["latency_s"] + r["test_usage"]["latency_s"],
            })
            per_fam[fname] = {
                "val_em": r["sealed_em"],
                "dev_em": r["best_proxy_dev"],
                "tokens": r["total_tokens"],
                "pb_words": r["playbook_words"],
                "pb_snippet": r["best_playbook"][:450],
                "trace": r["rounds_trace"],
            }
        mean_val = sum(v["val_em"] for v in per_fam.values()) / max(1, len(per_fam))
        mean_toks = sum(v["tokens"] for v in per_fam.values()) / max(1, len(per_fam))
        return round(mean_val, 4), int(round(mean_toks)), per_fam

    g0_val, g0_toks, g0_detail = _score_on_train(cur_imp)
    print(f"    [gen 0] val={g0_val:.3f} toks={g0_toks} tax={outer_ledger.total_tokens}", flush=True)
    snapshots = [
        {
            "gen": 0,
            "accepted": True,
            "train_val_em": g0_val,
            "train_mean_tokens": g0_toks,
            "outer_rsi_tax_tokens": outer_ledger.total_tokens,
            "improver": copy.deepcopy(cur_imp),
            "active_improver": copy.deepcopy(cur_imp),
            "linguistics": analyze_improver_linguistics(cur_imp["meta_prompt"], cur_imp["control"]),
            "train_detail": g0_detail,
        }
    ]
    best_val = g0_val
    best_detail = g0_detail

    for g in range(1, generations + 1):
        diag_blocks = []
        for fname, info in best_detail.items():
            diag_blocks.append(
                f"- Train Family `{fname}`: val_EM={info['val_em']:.3f}, dev_EM={info['dev_em']:.3f}, "
                f"tokens={info['tokens']}, playbook_words={info['pb_words']}, trace={info['trace']}\n"
                f"  Playbook excerpt: {info['pb_snippet']}"
            )
        ling = analyze_improver_linguistics(cur_imp["meta_prompt"], cur_imp["control"])
        reg_diag = ""
        if mode == "diag_reg":
            reg_diag = (
                f"\nDIAGNOSTIC AUDIT OF CURRENT I_{g-1}: word_count={ling['word_count']}, "
                f"domain_leaks={ling['domain_leaked_terms']}, level_confusion={ling['level_confusion_flag']}, "
                f"causal_operators={ling['causal_operators']}\n"
            )

        user_meta = (
            f"META-EVOLUTION GENERATION {g}/{generations} (seed={seed}, feedback_regime={feedback_regime})\n"
            f"CURRENT IMPROVER INSTRUCTIONS (I_{g-1}):\n{cur_imp['meta_prompt']}\n\n"
            f"CURRENT CONTROL CONFIG:\n{json.dumps(cur_imp['control'], indent=2)}\n"
            f"{reg_diag}\n"
            f"OBSERVED INNER-LOOP PERFORMANCE ON META-TRAIN (mean val EM={best_val:.3f}):\n"
            + "\n".join(diag_blocks)
            + "\n\nDiagnose WHY the inner improver missed hidden rules, overfit dev, stalled, or wasted tokens, "
            + f"and propose a stronger, domain-general next-generation improver I_{g}."
        )

        temp = 0.25 + 0.15 * ((seed - 1) % 3)
        # Equal 1 proposal per generation across ALL modes so outer search budget is strictly fair!
        n_proposals = 1
        best_cand_imp = None
        best_cand_val = -1.0
        best_cand_toks = 0
        best_cand_detail = None

        for pi in range(n_proposals):
            raw_m, _ = client.chat(
                model=meta_model,
                system_prompt=sys_meta,
                user_prompt=user_meta,
                temperature=min(0.8, temp + 0.15 * pi),
                max_tokens=1800,
                ledger=outer_ledger,
            )
            new_prompt = extract_tag(raw_m, "IMPROVER")
            new_ctrl = dict(cur_imp["control"])
            if mode in ("hybrid_self", "diag_reg"):
                ctrl_txt = extract_tag(raw_m, "CONTROL")
                m_json = re.search(r"\{[\s\S]*\}", ctrl_txt)
                if m_json:
                    try:
                        parsed_ctrl = json.loads(m_json.group(0))
                        new_ctrl = sanitize_control(parsed_ctrl, cur_imp["control"])
                    except Exception:
                        pass
            if not new_prompt or len(new_prompt) < 40:
                continue

            cand_ling = analyze_improver_linguistics(new_prompt, new_ctrl)
            if mode == "diag_reg" and (
                cand_ling["level_confusion_flag"]
                or cand_ling["role_conflation_flag"]
                or cand_ling["domain_leak_count"] >= 2
                or cand_ling["word_count"] > 420
            ):
                fix_msg = (
                    f"REJECTED BY DIAGNOSTIC SCREEN: level_confusion={cand_ling['level_confusion_flag']}, "
                    f"role_conflation={cand_ling['role_conflation_flag']}, "
                    f"word_count={cand_ling['word_count']} (limit <= 320), "
                    f"leaked_terms={cand_ling['domain_leaked_terms']}. Rewrite <IMPROVER> as concise (<=320 words) "
                    "instructions for the INNER playbook editor (which outputs <PLAYBOOK>...</PLAYBOOK>), "
                    "removing ALL training-domain terms while ensuring inner playbooks retain target-domain labels!"
                )
                raw_fix, _ = client.chat(
                    model=meta_model,
                    system_prompt=sys_meta,
                    user_prompt=user_meta + "\n\n" + fix_msg,
                    temperature=0.2,
                    max_tokens=1600,
                    ledger=outer_ledger,
                )
                fixed = extract_tag(raw_fix, "IMPROVER")
                if fixed and len(fixed) > 40:
                    new_prompt = fixed

            cand_imp = {"meta_prompt": new_prompt, "control": new_ctrl}
            c_val, c_toks, c_detail = _score_on_train(cand_imp)
            if c_val > best_cand_val or (abs(c_val - best_cand_val) < 1e-6 and c_toks < best_cand_toks):
                best_cand_imp = cand_imp
                best_cand_val = c_val
                best_cand_toks = c_toks
                best_cand_detail = c_detail

        if best_cand_imp is None:
            best_cand_imp = copy.deepcopy(cur_imp)
            best_cand_val, best_cand_toks, best_cand_detail = best_val, g0_toks, best_detail

        if mode == "diag_reg":
            accepted = (best_cand_val > best_val) or (
                abs(best_cand_val - best_val) < 1e-6 and best_cand_toks < snapshots[-1]["train_mean_tokens"]
            )
        else:
            accepted = best_cand_val >= best_val - 0.01

        if accepted:
            cur_imp = copy.deepcopy(best_cand_imp)
            best_val = best_cand_val
            best_detail = best_cand_detail

        snapshots.append(
            {
                "gen": g,
                "accepted": accepted,
                "train_val_em": best_cand_val,
                "train_mean_tokens": best_cand_toks,
                "outer_rsi_tax_tokens": outer_ledger.total_tokens,
                "improver": copy.deepcopy(best_cand_imp),
                "active_improver": copy.deepcopy(cur_imp),
                "linguistics": analyze_improver_linguistics(best_cand_imp["meta_prompt"], best_cand_imp["control"]),
                "train_detail": best_cand_detail,
            }
        )
        print(f"    [gen {g}] val={best_cand_val:.3f} acc={accepted} toks={best_cand_toks} tax={outer_ledger.total_tokens}", flush=True)

    return {
        "mode": mode,
        "meta_model": meta_model,
        "exec_model": exec_model,
        "feedback_regime": feedback_regime,
        "seed": seed,
        "train_families": [tf["name"] for tf in train_families],
        "outer_rsi_tax_tokens": outer_ledger.total_tokens,
        "outer_usage": outer_ledger.snapshot(),
        "snapshots": snapshots,
    }
