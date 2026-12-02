#!/usr/bin/env python3
"""Fetch verified arXiv Atom metadata and extract full-text HTML sections for key RSI papers."""

import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

CORPUS_IDS = [
    # --- 7 Explicitly Named Direct Competitor Benchmarks ---
    ("AI4AI-Bench", "2608.20318"),
    ("PAST-Bench", "2608.04003"),
    ("RSIGym", "2610.10310"),
    ("GDPevo", "2608.03764"),
    ("RSE-Bench", "2610.19910"),
    ("Skill-Infinity", "2610.35434"),
    ("RSI-Env", "2611.01736"),
    # --- Direct Competitor Benchmarks & Evaluation Suites (2026) ---
    ("Evo-Bench", "2608.09096"),
    ("RSIBench-Data", "2607.25886"),
    ("RecurSciBench", "2611.32508"),
    ("EvoLink-Bench", "2611.34400"),
    ("PATH-Bench", "2608.01149"),
    ("AgentStream", "2608.00155"),
    ("CLE-ContinualLearningExam", "2610.33956"),
    ("AhaBench", "2609.05435"),
    ("SEABench", "2609.35596"),
    ("SEA-Eval", "2604.08988"),
    ("SkillsBench", "2602.12670"),
    # --- Critical Audits, Attribution & Diagnostic Studies (2026) ---
    ("Auditing-the-Product", "2610.27610"),
    ("Harness-Delta-Attribution", "2610.22466"),
    ("Harness-Updating-Not-Benefit", "2605.30621"),
    ("The-RSI-Tax", "2611.13524"),
    ("Beneath-the-Surface", "2611.07624"),
    ("Winners-Curse-RSI", "2610.09239"),
    ("Harness-Evolution-Ceiling", "2610.11655"),
    ("Topic-Disjoint-GEPA", "2610.12601"),
    ("Read-Route-Patch", "2611.18585"),
    # --- Core RSI / Self-Evolving Methods & Surveys (2025-2026) ---
    ("DGM", "2505.22954"),
    ("HyperAgents", "2603.19461"),
    ("Meta-Harness", "2603.28052"),
    ("RRSI", "2609.24972"),
    ("GEPA", "2507.19457"),
    ("ACE", "2510.04618"),
    ("Live-SWE-agent", "2511.13646"),
    ("EvoSkill", "2603.02766"),
    ("SkillRL", "2603.24639"),
    ("MetaSkill-Evolve", "2607.05297"),
    ("Continual-Harness", "2605.09998"),
    ("ADIAS", "2608.06410"),
    ("RSI-Survey-2026", "2607.07663"),
    ("SEA-Survey-2025", "2507.21046"),
    ("RSI-Research-Agents", "2609.26457"),
    # --- ACL / cs.CL 2025-2026 RSI, Meta-Evolution & Feedback Methods ---
    ("Meta-n", "2608.24735"),
    ("Self-Evolving-Agent-Harness", "2610.18813"),
    ("ACE-RL", "2611.16409"),
    ("ELITE-EvalFree-RSI", "2611.21056"),
    ("TT-RSI", "2611.30965"),
    ("Item-Level-Prompt-Opt", "2610.19084"),
    ("ETGPO", "2602.00997"),
    ("AdaGEPA", "2609.39927"),
    ("PrefPO", "2603.19311"),
    ("A-CEGIS", "2609.02892"),
    ("Legal-Rule-Induction", "2505.14104"),
    ("RSI-Arena", "2610.33624"),
    ("LLM-as-a-Judge-Survey-EMNLP25", "2411.15594"),
    ("GSM-Symbolic-ICLR25", "2410.05229"),
]

DEEP_READ_KEYS = {
    "AI4AI-Bench", "PAST-Bench", "RSIGym", "GDPevo", "RSE-Bench",
    "Skill-Infinity", "RSI-Env", "Evo-Bench", "RSIBench-Data",
    "RecurSciBench", "EvoLink-Bench", "Auditing-the-Product",
    "Harness-Delta-Attribution", "Harness-Updating-Not-Benefit",
    "The-RSI-Tax", "Beneath-the-Surface", "Winners-Curse-RSI",
    "HyperAgents", "RRSI", "CLE-ContinualLearningExam",
    "PATH-Bench", "AgentStream", "SEABench", "SEA-Eval",
}


def fetch_metadata():
    ids = [aid for _, aid in CORPUS_IDS]
    alias_by_id = {aid: alias for alias, aid in CORPUS_IDS}
    records = []
    # Batch in chunks of 20 for reliability
    for i in range(0, len(ids), 20):
        chunk = ids[i:i + 20]
        url = "https://export.arxiv.org/api/query?id_list=" + ",".join(chunk) + "&max_results=30"
        req = urllib.request.Request(url, headers={"User-Agent": "RSIBench-LitReview/1.0"})
        with urllib.request.urlopen(req, timeout=40) as resp:
            xml_data = resp.read()
        ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        root = ET.fromstring(xml_data)
        for e in root.findall("a:entry", ns):
            raw_id = e.find("a:id", ns).text.split("/abs/")[-1]
            base_id = re.sub(r"v\d+$", "", raw_id)
            title_el = e.find("a:title", ns)
            if title_el is None or not title_el.text:
                continue
            title = " ".join(title_el.text.split())
            summary = " ".join(e.find("a:summary", ns).text.split())
            pub = e.find("a:published", ns).text[:10]
            upd = e.find("a:updated", ns).text[:10]
            authors = [a.find("a:name", ns).text for a in e.findall("a:author", ns)]
            cats = [c.attrib.get("term", "") for c in e.findall("a:category", ns)]
            comment_el = e.find("arxiv:comment", ns)
            comment = comment_el.text.strip() if comment_el is not None and comment_el.text else ""
            records.append({
                "alias": alias_by_id.get(base_id, base_id),
                "arxiv_id": raw_id,
                "base_id": base_id,
                "url": f"https://arxiv.org/abs/{base_id}",
                "title": title,
                "published": pub,
                "updated": upd,
                "authors": authors,
                "categories": cats,
                "comment": comment,
                "abstract": summary,
            })
        time.sleep(1.0)
    os.makedirs("literature", exist_ok=True)
    with open("literature/arxiv_metadata_verified.json", "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(records)} verified arXiv entries to literature/arxiv_metadata_verified.json")
    return records


def strip_html_to_sections(raw_html):
    # Extract GitHub / code URLs before stripping
    urls = sorted(set(re.findall(r"https?://(?:github\.com|huggingface\.co|gitlab\.com)/[A-Za-z0-9_.\-/]+", raw_html)))
    # Remove script/style/math tags clutter
    cleaned = re.sub(r"<(script|style|nav|footer)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    # Mark headings
    cleaned = re.sub(r"<h([1-4])[^>]*>(.*?)</h\1>", lambda m: f"\n\n### H{m.group(1)}: " + re.sub(r"<[^>]+>", "", m.group(2)).strip() + "\n", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"</?(p|div|li|tr|section|br)[^>]*>", "\n", cleaned, flags=re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # Truncate References section to keep content focused
    ref_m = re.search(r"\n### H[1-3]:\s*(References|Bibliography)\b", cleaned, re.I)
    if ref_m:
        cleaned = cleaned[:ref_m.start()]
    return cleaned.strip(), urls


def fetch_full_texts(records):
    out_dir = "/private/tmp/rsibench_papers_txt"
    os.makedirs(out_dir, exist_ok=True)
    summary_rows = []
    for r in records:
        if r["alias"] not in DEEP_READ_KEYS:
            continue
        aid = r["arxiv_id"]
        base_id = r["base_id"]
        txt_path = os.path.join(out_dir, f"{r['alias']}_{base_id}.txt")
        status = "skip"
        code_urls = []
        chars = 0
        for url in [f"https://arxiv.org/html/{aid}", f"https://arxiv.org/html/{base_id}"]:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 RSIBench-Research/1.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw = resp.read().decode("utf-8", "replace")
                if len(raw) > 5000 and "<article" in raw.lower():
                    text, code_urls = strip_html_to_sections(raw)
                    with open(txt_path, "w") as f:
                        f.write(f"ALIAS: {r['alias']}\nTITLE: {r['title']}\nARXIV: {aid}\nCODE_URLS: {code_urls}\n\n")
                        f.write(text)
                    status = "html_ok"
                    chars = len(text)
                    break
            except Exception as e:
                status = f"err:{type(e).__name__}"
        summary_rows.append((r["alias"], base_id, status, chars, code_urls[:3]))
        print(f"  {r['alias']:28s} {base_id:12s} {status:16s} chars={chars:7d} code={code_urls[:2]}")
        time.sleep(0.4)
    with open(os.path.join(out_dir, "_index.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)


if __name__ == "__main__":
    recs = fetch_metadata()
    if "--full" in sys.argv:
        fetch_full_texts(recs)
