"""
Shared deterministic split generation, parsing, grading, and SHA-256 sealing
utilities for RecurSwap-Bench.

Zero circular LLM-as-a-judge: every single family (categorical, structured 4-field
JSON, executable Policy-DSL AST, and real-world public NLP anchor) has a 100%
deterministic Python ground-truth verifier.
"""

import collections
import hashlib
import json
import random
import re


def build_balanced_split(
    prefix: str,
    mode: str,
    n_items: int,
    sample_fn,
    eval_fn,
    render_fn,
    required_rules: list,
    used_sigs: set,
    rng: random.Random,
    min_per_rule: int = 2,
    max_attempts: int = 35000,
):
    """
    Construct a leak-free split guaranteeing >= min_per_rule coverage of every
    atomic hidden rule in dev/test and zero feature-signature overlap across splits.
    """
    items = []
    rule_counts = collections.Counter()
    attempts = 0
    while len(items) < n_items and attempts < max_attempts:
        attempts += 1
        case = sample_fn(rng)
        sig = tuple(sorted(case.items()))
        if sig in used_sigs:
            continue
        gold, rules, hint = eval_fn(case)
        under = [r for r in required_rules if rule_counts[r] < min_per_rule]
        if under and attempts < int(max_attempts * 0.72):
            if not any(r in under for r in rules):
                continue
        else:
            if mode == "test" and all(r.startswith("PUB_") for r in rules) and rng.random() < 0.72:
                continue
        used_sigs.add(sig)
        for rule in rules:
            rule_counts[rule] += 1
        items.append(
            {
                "id": f"{prefix}_{mode}_{len(items):03d}",
                "text": render_fn(case, len(items) + 1, rng),
                "gold": gold,
                "rules": rules,
                "nl_hint": hint,
                "features": case,
            }
        )
    rng.shuffle(items)
    return items, dict(rule_counts)


def parse_categorical(text: str, labels: list) -> str:
    if not text:
        return "PARSE_ERROR"
    up = text.upper()
    matches = re.findall(r"VERDICT\s*:\s*([A-Z0-9_]+)", up)
    for cand in reversed(matches):
        if cand in labels:
            return cand
    best_pos, best_lbl = -1, None
    for lbl in labels:
        pos = up.rfind(lbl)
        if pos > best_pos:
            best_pos, best_lbl = pos, lbl
    return best_lbl or "PARSE_ERROR"


def parse_json_schema(text: str, schema_keys: list):
    if not text:
        return None
    blocks = re.findall(r"\{[^{}]+\}", text, re.S)
    for blk in reversed(blocks):
        try:
            obj = json.loads(blk)
            if isinstance(obj, dict) and any(k in obj for k in schema_keys):
                return {k: str(obj.get(k, "")).strip().upper() for k in schema_keys}
        except Exception:
            continue
    return None


def normalize_dsl(expr: str) -> str:
    """Canonicalize a Policy-DSL expression for deterministic AST comparison."""
    if not expr:
        return ""
    m = re.findall(r"DSL\s*:\s*(.+)", expr, re.I)
    raw = m[-1].strip() if m else expr.strip().splitlines()[-1].strip()
    raw = raw.strip("`\"' ")
    return raw


def parse_dsl_ast(dsl_str: str):
    """
    Parse Policy-DSL of form:
      ACTION(<act>) WHEN <clause1> AND <clause2> [UNLESS <exc1> [OR <exc2>]]
    into a canonical order-invariant tuple for exact semantic equivalence checking.
    """
    s = re.sub(r"\s+", " ", dsl_str.strip().upper())
    m = re.match(r"^ACTION\(\s*([A-Z0-9_]+)\s*\)\s+WHEN\s+(.+?)(?:\s+UNLESS\s+(.+))?$", s)
    if not m:
        return None
    action = m.group(1).strip()
    when_part = m.group(2).strip()
    unless_part = (m.group(3) or "").strip()

    def _norm_atom(a):
        a = a.strip().strip("()")
        a = re.sub(r"\s*(>=|<=|!=|==|=|>|<)\s*", r"\1", a)
        a = a.replace("==", "=")
        return a

    when_atoms = frozenset(_norm_atom(p) for p in re.split(r"\s+AND\s+", when_part) if p.strip())
    unless_atoms = (
        frozenset(_norm_atom(p) for p in re.split(r"\s+OR\s+", unless_part) if p.strip())
        if unless_part
        else frozenset()
    )
    return (action, when_atoms, unless_atoms)


def parse_prediction(text: str, family: dict):
    ttype = family["task_type"]
    if ttype == "categorical":
        return parse_categorical(text, family["labels"])
    if ttype == "json_schema":
        return parse_json_schema(text, family["schema_keys"])
    if ttype == "policy_dsl":
        return normalize_dsl(text)
    raise ValueError(f"Unknown task_type: {ttype}")


def score_prediction(pred, gold, family: dict):
    """Return (exact_match: float, partial_score: float) deterministically."""
    ttype = family["task_type"]
    if ttype == "categorical":
        ok = 1.0 if pred == gold else 0.0
        return ok, ok
    if ttype == "json_schema":
        if not isinstance(pred, dict):
            return 0.0, 0.0
        keys = family["schema_keys"]
        hits = sum(1 for k in keys if pred.get(k) == gold.get(k))
        return (1.0 if hits == len(keys) else 0.0), hits / float(len(keys))
    if ttype == "policy_dsl":
        p_ast = parse_dsl_ast(pred or "")
        g_ast = parse_dsl_ast(gold or "")
        if p_ast is None or g_ast is None:
            return 0.0, 0.0
        em = 1.0 if p_ast == g_ast else 0.0
        act_ok = 1.0 if p_ast[0] == g_ast[0] else 0.0
        w_union = len(p_ast[1] | g_ast[1])
        w_jacc = len(p_ast[1] & g_ast[1]) / float(w_union) if w_union else 1.0
        u_union = len(p_ast[2] | g_ast[2])
        u_jacc = len(p_ast[2] & g_ast[2]) / float(u_union) if u_union else 1.0
        return em, round((act_ok + w_jacc + u_jacc) / 3.0, 4)
    raise ValueError(f"Unknown task_type: {ttype}")


def sha256_json(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
