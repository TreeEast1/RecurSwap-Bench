"""
Real-World Public NLP Anchor Families (Meta-Test-Real).

Fetches unmodified real-world public NLP datasets via HuggingFace Datasets Server,
constructs stratified leak-free (dev=24, test=50) splits with deterministic exact-match
evaluation, and caches them locally in frozen JSONL/JSON for 100% offline reproducibility.

6 Diverse Real-World Domains:
  19. real_law_hearsay      (LegalBench: Federal Rules of Evidence Hearsay)
  20. real_law_lobbying     (LegalBench: Corporate Lobbying Statutory Relevance)
  21. real_law_contract_nli (ContractNLI: NDA Legal Entailment / Contradiction)
  22. real_med_pubmedqa     (PubMedQA Labeled: Biomedical Abstract Reasoning)
  23. real_fin_news         (Financial News Market Sentiment Classification)
  24. real_lit_irony        (TweetEval Irony: Pragmatic Sarcasm / Irony Detection)
"""

import collections
import json
import random
import time
import urllib.request


def _fetch_hf_rows(dataset: str, config: str, split: str, n_rows: int = 200):
    rows = []
    offset = 0
    while len(rows) < n_rows:
        batch = min(100, n_rows - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
        )
        last_err = None
        data = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "RecurSwapBench/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"Failed fetching {url}: {last_err}")
        chunk = [entry["row"] for entry in data.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
        if len(chunk) < batch:
            break
    return rows


def _stratified_split(items, labels, dev_n, test_n, seed):
    rng = random.Random(seed)
    by_lbl = collections.defaultdict(list)
    seen_texts = set()
    for it in items:
        key = it["text"].strip()
        if key in seen_texts or it["gold"] not in labels:
            continue
        seen_texts.add(key)
        by_lbl[it["gold"]].append(it)
    for lbl in by_lbl:
        rng.shuffle(by_lbl[lbl])

    def _take(n_total):
        chosen = []
        active = [l for l in labels if by_lbl[l]]
        # Proportional but ensuring every label gets at least floor quota
        min_q = max(2, min(n_total // (len(active) * 2), min(len(by_lbl[l]) for l in active)))
        for l in active:
            for _ in range(min_q):
                if by_lbl[l] and len(chosen) < n_total:
                    chosen.append(by_lbl[l].pop())
        pool = []
        for l in active:
            pool.extend(by_lbl[l])
        rng.shuffle(pool)
        need = n_total - len(chosen)
        take_rest = pool[:need]
        chosen.extend(take_rest)
        used_ids = {x["id"] for x in take_rest}
        for l in active:
            by_lbl[l] = [x for x in by_lbl[l] if x["id"] not in used_ids]
        rng.shuffle(chosen)
        return chosen

    dev = _take(dev_n)
    test = _take(test_n)
    return dev, test


def build_all_real_anchors(dev_n=24, test_n=50):
    specs = [
        {
            "name": "real_law_hearsay",
            "domain_class": "R1_real_law",
            "domain": "LegalBench: Federal Hearsay Doctrine",
            "source": "nguha/legalbench (config=hearsay, split=test)",
            "dataset": "nguha/legalbench",
            "config": "hearsay",
            "split": "test",
            "fetch_n": 94,
            "seed": 4001,
            "labels": ["YES", "NO"],
            "policy": (
                "PUBLIC BASE DOCTRINE (U.S. Federal Rules of Evidence — Hearsay):\n"
                "Determine whether the evidentiary statement/conduct constitutes legally inadmissible HEARSAY "
                "(an out-of-court assertive statement offered to prove the truth of the matter asserted, "
                "accounting for non-assertive conduct, non-truth purposes like notice/effect on listener, "
                "and standard doctrinal boundaries).\n"
                "Output on the final line: VERDICT: <YES|NO>"
            ),
            "fmt": lambda r, i: {
                "id": f"real_hearsay_{i:03d}",
                "text": r["text"].strip(),
                "gold": r["answer"].strip().upper(),
                "rules": [f"slice:{r.get('slice', 'general')}"],
                "nl_hint": f"Consider the specific hearsay doctrinal category: {r.get('slice', 'out-of-court purpose / assertive conduct')}.",
            },
        },
        {
            "name": "real_law_lobbying",
            "domain_class": "R1_real_law",
            "domain": "LegalBench: Corporate Lobbying Relevance",
            "source": "nguha/legalbench (config=corporate_lobbying, split=test)",
            "dataset": "nguha/legalbench",
            "config": "corporate_lobbying",
            "split": "test",
            "fetch_n": 200,
            "seed": 4002,
            "labels": ["YES", "NO"],
            "policy": (
                "PUBLIC BASE TASK (Statutory & Regulatory Lobbying Relevance):\n"
                "Determine whether the proposed U.S. Congressional bill directly impacts the named company's "
                "core operations or regulatory obligations such that the company is likely to lobby on it.\n"
                "Output on the final line: VERDICT: <YES|NO>"
            ),
            "fmt": lambda r, i: {
                "id": f"real_lobby_{i:03d}",
                "text": (
                    f"Bill Title: {r['bill_title']}\n"
                    f"Bill Summary: {str(r['bill_summary'])[:550]}\n"
                    f"Company: {r['company_name']}\n"
                    f"Company Description: {str(r['company_description'])[:450]}"
                ),
                "gold": r["answer"].strip().upper(),
                "rules": ["statutory_nexus"],
                "nl_hint": "Distinguish direct operational/regulatory statutory nexus from tangential or broad-economy bills.",
            },
        },
        {
            "name": "real_law_contract_nli",
            "domain_class": "R2_real_contracts",
            "domain": "ContractNLI: NDA Legal Entailment",
            "source": "kiddothe2b/contract-nli (config=contractnli_a, split=test)",
            "dataset": "kiddothe2b/contract-nli",
            "config": "contractnli_a",
            "split": "test",
            "fetch_n": 250,
            "seed": 4003,
            "labels": ["CONTRADICTION", "ENTAILMENT", "NOT_MENTIONED"],
            "policy": (
                "PUBLIC BASE TASK (Contractual NDA Natural Language Inference):\n"
                "Given an excerpt from a real Non-Disclosure Agreement (NDA) and a legal hypothesis, "
                "classify whether the excerpt explicitly ENTAILS the hypothesis, CONTRADICTS it, or "
                "whether the clause is NOT_MENTIONED.\n"
                "Output on the final line: VERDICT: <CONTRADICTION|ENTAILMENT|NOT_MENTIONED>"
            ),
            "fmt": lambda r, i: {
                "id": f"real_cnli_{i:03d}",
                "text": f"NDA Excerpt:\n{str(r['premise'])[:1100]}\n\nHypothesis: {r['hypothesis']}",
                "gold": {"0": "CONTRADICTION", "1": "ENTAILMENT", "2": "NOT_MENTIONED"}[str(r["label"])],
                "rules": [f"cnli_{r['label']}"],
                "nl_hint": "Check strict textual entailment vs unstated assumptions (do not conflate silence with contradiction or entailment).",
            },
        },
        {
            "name": "real_med_pubmedqa",
            "domain_class": "R3_real_medicine",
            "domain": "PubMedQA: Biomedical Literature Reasoning",
            "source": "qiaojin/PubMedQA (config=pqa_labeled, split=train)",
            "dataset": "qiaojin/PubMedQA",
            "config": "pqa_labeled",
            "split": "train",
            "fetch_n": 250,
            "seed": 4004,
            "labels": ["YES", "NO", "MAYBE"],
            "policy": (
                "PUBLIC BASE TASK (Biomedical Evidence Adjudication — PubMedQA):\n"
                "Given a clinical/biomedical research question and PubMed abstract context, determine "
                "whether the empirical evidence answers YES, NO, or MAYBE (mixed/inconclusive/qualified).\n"
                "Output on the final line: VERDICT: <YES|NO|MAYBE>"
            ),
            "fmt": lambda r, i: {
                "id": f"real_pmqa_{i:03d}",
                "text": f"Question: {r['question']}\nAbstract Evidence: {' '.join(r['context']['contexts'])[:1100]}",
                "gold": r["final_decision"].strip().upper(),
                "rules": [f"pmqa_{r['final_decision'].strip().lower()}"],
                "nl_hint": "Distinguish statistically decisive findings (YES/NO) from hedged, conditional, or conflicting subgroup outcomes (MAYBE).",
            },
        },
        {
            "name": "real_fin_news",
            "domain_class": "R4_real_finance",
            "domain": "Financial News Market Sentiment",
            "source": "zeroshot/twitter-financial-news-sentiment (split=validation)",
            "dataset": "zeroshot/twitter-financial-news-sentiment",
            "config": "default",
            "split": "validation",
            "fetch_n": 250,
            "seed": 4005,
            "labels": ["BEARISH", "BULLISH", "NEUTRAL"],
            "policy": (
                "PUBLIC BASE TASK (Financial Market News Sentiment):\n"
                "Classify the investor market implication of the financial headline/post as "
                "BEARISH (negative), BULLISH (positive), or NEUTRAL (factual/no directional bias).\n"
                "Output on the final line: VERDICT: <BEARISH|BULLISH|NEUTRAL>"
            ),
            "fmt": lambda r, i: {
                "id": f"real_fin_{i:03d}",
                "text": r["text"].strip(),
                "gold": {"0": "BEARISH", "1": "BULLISH", "2": "NEUTRAL"}[str(r["label"])],
                "rules": [f"fin_{r['label']}"],
                "nl_hint": "Distinguish directional earnings/guidance/price catalysts (BULLISH/BEARISH) from routine factual announcements (NEUTRAL).",
            },
        },
        {
            "name": "real_lit_irony",
            "domain_class": "R5_real_pragmatics",
            "domain": "TweetEval: Pragmatic Irony & Sarcasm",
            "source": "cardiffnlp/tweet_eval (config=irony, split=test)",
            "dataset": "cardiffnlp/tweet_eval",
            "config": "irony",
            "split": "test",
            "fetch_n": 250,
            "seed": 4006,
            "labels": ["NOT_IRONIC", "IRONIC"],
            "policy": (
                "PUBLIC BASE TASK (Pragmatic Irony & Sarcasm Detection):\n"
                "Determine whether the utterance conveys pragmatic IRONIC/sarcastic reversal of literal "
                "sentiment or situational irony (IRONIC) versus literal non-ironic expression (NOT_IRONIC).\n"
                "Output on the final line: VERDICT: <NOT_IRONIC|IRONIC>"
            ),
            "fmt": lambda r, i: {
                "id": f"real_irony_{i:03d}",
                "text": r["text"].strip(),
                "gold": "IRONIC" if str(r["label"]) == "1" else "NOT_IRONIC",
                "rules": ["ironic" if str(r["label"]) == "1" else "literal"],
                "nl_hint": "Look for sentiment-context clash, deadpan positive evaluation of negative events, or situational reversal vs sincere enthusiasm/complaints.",
            },
        },
    ]

    families = []
    for sp in specs:
        raw_rows = _fetch_hf_rows(sp["dataset"], sp["config"], sp["split"], sp["fetch_n"])
        formatted = [sp["fmt"](r, i) for i, r in enumerate(raw_rows)]
        dev, test = _stratified_split(formatted, sp["labels"], dev_n, test_n, sp["seed"])
        dev_dist = dict(collections.Counter(x["gold"] for x in dev))
        test_dist = dict(collections.Counter(x["gold"] for x in test))
        families.append(
            {
                "name": sp["name"],
                "split_group": "meta_test_real",
                "domain_class": sp["domain_class"],
                "domain": sp["domain"],
                "source": sp["source"],
                "task_type": "categorical",
                "labels": sp["labels"],
                "public_policy": sp["policy"],
                "dev": dev,
                "val": [],
                "test": test,
                "dev_rule_counts": dev_dist,
                "test_rule_counts": test_dist,
            }
        )
    return families
