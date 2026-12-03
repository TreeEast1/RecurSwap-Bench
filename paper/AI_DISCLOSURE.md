# AI-Assisted Research & Writing Disclosure Ledger (ACL Policy Compliance)

This ledger records all AI system involvement across the lifecycle of this project to ensure full transparency and compliance with ACL 2027 authorship, ethics, and AI-use disclosure guidelines.

## Milestone 1 — Phase 1: Resource Audit, Literature Review, Ideation & Pilot 0 (2026-11-30)
- **Primary Coding & Research Assistant**: Codex (desktop agent) assisted with:
  - Environment discovery and hardware/API diagnostics (`RESOURCE_PROFILE.md`).
  - Automated metadata retrieval and full-text extraction via official arXiv Atom API and arXiv HTML (`literature/fetch_corpus.py`, `literature/arxiv_metadata_verified.json`, `literature/references.bib`). All 52 citations were verified directly against primary arXiv sources.
  - Drafting structured literature syntheses, candidate research direction comparisons, adversarial kill-argument stress tests, and Pilot 0 experimental harness code (`experiments/pilot0_recurswap.py`).
- **Evaluated Subject Models in Pilot 0**: `tencent-hy/hy4-flash` and `tencent-hy/hy4` served strictly as **experimental subjects** (task solvers, inner improvers, and outer meta-evolvers), NEVER as ground-truth labelers or evaluators. All Pilot 0 task labels and accuracy metrics were computed by deterministic symbolic Python rule engines.
- **Human Oversight & Verification**: Final research direction selection, benchmark freeze approval, prose faithfulness spot-audits, and all manuscript claims remain under human researcher review and responsibility.

## Milestone 2 — E2/E3 Provider Transition (2026-12-01)

- Codex assisted with API route checks, the SZU shutdown, and starting the authorized BST GLM evaluation. The BST GLM outputs carry their own provider attribution. The runner uses the existing CORE-12 split and deterministic evaluator.

## Milestone 3 — Public Benchmark Launch README (2026-12-02)

- Codex drafted the Chinese and English README, checked the evaluation description against the public implementation and frozen manifest, and documented the release status and offline integrity check.
- OpenAI image generation produced the README cover and cold-start swap illustration. Codex integrated the images and checked the order of stages against the documented protocol.
## Milestone 4 — Measured-Results README Update (2026-12-03)

- Codex read the saved checkpoints and `results/v1/analysis_summary.json`, then added the completed and incomplete evaluation counts, metrics, and dimensions to the public README.
- No raw result file, frozen split, evaluator, or figure was regenerated or edited for this page update. The human researcher remains responsible for the reported claims.
