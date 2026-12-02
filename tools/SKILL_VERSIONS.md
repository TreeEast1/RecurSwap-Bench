# AutoResearch Skills Audit & Provenance

Audited on: 2026-11-30

All upstream repositories were inspected locally (shallow clone to `/private/tmp/autoresearch_repos`) for Codex compatibility, actual `SKILL.md` workflow logic, dependencies, and security hygiene (network endpoints, shell execution, data exfiltration risks).

| Repository | Inspected Commit / Version | Adoption Decision | Security Audit Summary | Role in RSIBench |
|---|---|---|---|---|
| `wanshuiyin/Auto-claude-code-research-in-sleep` (ARIS) | `3c2cf02` (2026-11-30) | **Primary Workflow (Codex-native `skills/skills-codex/`) + Vendored 4 stdlib Python tools in `tools/aris/`** | Audited `arxiv_fetch.py`, `semantic_scholar_fetch.py`, `openalex_fetch.py`, `verify_papers.py`: only query official public academic APIs (`export.arxiv.org`, `api.semanticscholar.org`, `api.openalex.org`, `api.crossref.org`); zero telemetry or credential access. Excluded unused MCP bridges (`feishu`, `modal`, `vast-gpu`, `claude-review`). | Primary research pipeline: `research-lit` -> `idea-creator` -> `novelty-check` -> `kill-argument` -> `research-review` -> `experiment-plan` -> `citation-audit` -> `paper-write`. |
| `leo-lilinxiao/codex-autoresearch` | `0089369` (2026-11-19) | **Adopted for Phase 2+ quantitative iteration; scripts vendored in `tools/codex_autoresearch/`** | Audited `autoresearch.py` and `autoresearch_core.py`: zero external URLs; pure local Git + metric execution harness (`hypothesize -> change -> measure -> keep/revert`). | Controlled autonomous iteration loop for pilot verification, baseline tuning, and reproducible experiment logging. |
| `Imbad0202/academic-research-skills-codex` | `d300ddc` (`v3.24.5+codex.1`, 2026-11-26) | **Supplementary Academic Quality & Review Reference** | Audited `SECURITY.md` and `skills/academic-research-suite/SKILL.md`: clean Codex adapter for literature screening, citation verification, reviewer simulation, and ACL ethics/AI-disclosure compliance. | Supplementary ACL reviewer checklist, systematic literature matrix quality audit, citation cross-check, and AI-use disclosure ledger. |
| `karpathy/autoresearch` | `228791f` (2026-03-25) | **Conceptual Pattern Only (Not Installed)** | Single-GPU nanoGPT pretraining loop (`prepare.py` frozen eval + `train.py` mutable + fixed 5-min budget). | Adopted core scientific discipline: **frozen immutable evaluator**, **strict fixed budget**, and **append-only experiment ledger (`results.tsv`)**. |
| `K-Dense-AI/scientific-agent-skills` | `v2.72.0` (arXiv:2609.00065) | **Not Installed** | 177 skills primarily targeting bioinformatics, cheminformatics, clinical/regulatory, Earth science, and lab automation. | High overlap with ARIS/ARS on general ML writing while adding unnecessary wet-lab bulk; skipped to avoid infrastructure bloat. |

## Vendored Local Helpers

- `tools/aris/arxiv_fetch.py` -- arXiv Atom API search and metadata extraction
- `tools/aris/semantic_scholar_fetch.py` -- Semantic Scholar Graph API search & citation lookup
- `tools/aris/openalex_fetch.py` -- OpenAlex works/venue search
- `tools/aris/verify_papers.py` -- Automated citation & bibliographic provenance verifier
- `tools/codex_autoresearch/autoresearch.py`, `autoresearch_core.py`, `autoresearch_report.py` -- Reversible experiment tracker & HTML/TSV reporter
