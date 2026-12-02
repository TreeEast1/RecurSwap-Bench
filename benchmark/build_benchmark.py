#!/usr/bin/env python3
"""
Build, validate, and SHA-256 freeze RecurSwap-Bench v1.0 (24 Multi-Domain Families).

Splits:
  - Meta-Train (4 families): Medicine, Law, Finance, Natural Science (dev=24, val=30, test=50)
  - Meta-Test-ID (8 unseen families): 2 per domain across Medicine, Law, Finance, Natural Science (dev=28, test=50)
  - Meta-Test-OOD (6 unseen families): Literature/Philology/Pragmatics + JSON IE + Policy-DSL AST (dev=24-28, test=50)
  - Meta-Test-Real (6 untouched real-world public NLP anchors): LegalBench, ContractNLI, PubMedQA, FinNews, TweetEval (dev=24, test=50)

Total frozen sealed test items across 20 Meta-Test families: 1,000 items.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.families.common import parse_prediction, score_prediction, sha256_json
from benchmark.families.domains_id import build_all_id_families
from benchmark.families.domains_ood import build_all_ood_families
from benchmark.families.real_anchors import build_all_real_anchors


def verify_family(fam: dict):
    name = fam["name"]
    dev_texts = {x["text"] for x in fam["dev"]}
    val_texts = {x["text"] for x in fam.get("val", [])}
    test_texts = {x["text"] for x in fam["test"]}
    assert len(dev_texts & test_texts) == 0, f"{name}: dev/test text overlap!"
    assert len(dev_texts & val_texts) == 0, f"{name}: dev/val text overlap!"
    assert len(val_texts & test_texts) == 0, f"{name}: val/test text overlap!"
    assert len(fam["dev"]) >= 24, f"{name}: dev too small ({len(fam['dev'])})"
    assert len(fam["test"]) == 50, f"{name}: sealed test must be 50 ({len(fam['test'])})"

    # Verify 100% deterministic gold round-trip parsing & scoring
    for split_name in ("dev", "val", "test"):
        for it in fam.get(split_name, []):
            gold = it["gold"]
            if fam["task_type"] == "categorical":
                rendered = f"VERDICT: {gold}"
            elif fam["task_type"] == "json_schema":
                rendered = "JSON: " + json.dumps(gold)
            elif fam["task_type"] == "policy_dsl":
                rendered = f"DSL: {gold}"
            else:
                raise ValueError(fam["task_type"])
            parsed = parse_prediction(rendered, fam)
            em, sub = score_prediction(parsed, gold, fam)
            assert em == 1.0 and sub == 1.0, f"{name} {it['id']} failed verifier self-test: {parsed} vs {gold}"

    # Verify >= 2 coverage per rule in dev for all procedural families
    if fam["split_group"] != "meta_test_real":
        rc = fam["dev_rule_counts"]
        min_cnt = min(rc.values()) if rc else 0
        if min_cnt < 2:
            print(f"  [WARN] {name}: min dev rule count is {min_cnt} ({rc})")


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "v1")
    os.makedirs(out_dir, exist_ok=True)

    print("Building RecurSwap-Bench v1.0...")
    fams = []
    fams.extend(build_all_id_families())
    fams.extend(build_all_ood_families())
    fams.extend(build_all_real_anchors(dev_n=24, test_n=50))

    manifest = {
        "benchmark": "RecurSwap-Bench",
        "version": "1.0.0",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_families": len(fams),
        "meta_train_families": [],
        "meta_test_id_families": [],
        "meta_test_ood_families": [],
        "meta_test_real_families": [],
        "families": {},
    }

    # Strip internal `features` before saving public benchmark JSON (keep clean text/gold/rules/nl_hint)
    total_sealed = 0
    for fam in fams:
        verify_family(fam)
        clean = dict(fam)
        for sp in ("dev", "val", "test"):
            clean[sp] = [{k: v for k, v in it.items() if k != "features"} for it in fam.get(sp, [])]
        fpath = os.path.join(out_dir, f"{fam['name']}.json")
        with open(fpath, "w", encoding="utf-8") as handle:
            json.dump(clean, handle, indent=2, ensure_ascii=False)
        test_sha = sha256_json(clean["test"])
        dev_sha = sha256_json(clean["dev"])
        grp = fam["split_group"]
        manifest[f"{grp}_families"].append(fam["name"])
        if grp != "meta_train":
            total_sealed += len(clean["test"])
        manifest["families"][fam["name"]] = {
            "split_group": grp,
            "domain_class": fam["domain_class"],
            "domain": fam["domain"],
            "task_type": fam["task_type"],
            "source": fam.get("source", "procedural_mechanism_engine"),
            "dev_n": len(clean["dev"]),
            "val_n": len(clean.get("val", [])),
            "test_n": len(clean["test"]),
            "dev_rule_counts": fam["dev_rule_counts"],
            "dev_sha256": dev_sha,
            "sealed_test_sha256": test_sha,
        }
        min_rc = min(fam["dev_rule_counts"].values()) if fam["dev_rule_counts"] else 0
        print(
            f"  [OK] {fam['name']:28s} | {grp:14s} | {fam['task_type']:11s} | "
            f"dev={len(clean['dev']):2d} val={len(clean.get('val',[])):2d} test={len(clean['test']):2d} | "
            f"min_rc={min_rc} | test_sha={test_sha[:10]}"
        )

    manifest["total_meta_test_sealed_items"] = total_sealed
    manifest["manifest_sha256"] = sha256_json(manifest["families"])
    mpath = os.path.join(out_dir, "MANIFEST.json")
    with open(mpath, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"\nFROZEN RecurSwap-Bench v1.0: {len(fams)} families, {total_sealed} sealed Meta-Test items.")
    print(f"Manifest written to {mpath} (digest={manifest['manifest_sha256'][:16]})")


if __name__ == "__main__":
    main()
