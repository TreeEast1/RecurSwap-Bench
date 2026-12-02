# RSIBench (Working Title: **RecurSwap-Bench**) — Master Research Plan for ACL 2027 Main Conference

Version: `v1.0` (2026-11-30)  
Target Venue: **ACL 2027 Main Conference** (Long Paper, Evaluation & Analysis / Agents Track)  
Primary Direction: **RecurSwap-Bench** (Off-Diagonal Second-Order Recursive Self-Improvement + Feedback-Regime Audit in Language-Grounded Procedural Agents)  
Backup Direction: **ProxyDrift-RSI** (Standalone Verifier-Free / Proxy-Shift Goodhart Divergence Benchmark — currently integrated as Track B inside RecurSwap-Bench)

---

## 1. Core Research Question & Thesis

> **Central Research Question**: *Can LLM agents genuinely improve **how they improve** — evolving a language-encoded meta-improver operator $I_g$ that accelerates cold-start adaptation on unseen linguistic/procedural formalisms under strictly matched total token budgets — and how do second-order recursion, multi-generation stability, and Goodhart drift behave as feedback degrades from exact oracles to realistic binary, natural-language, and self-verified regimes?*

### Why This Paper Matters for ACL 2027 Main Conference
1. **Resolves the #1 Unsolved Measurement Problem of 2026 RSI**: Operationalizes all three formal evaluation requirements proved in `Auditing the Product, Not the Recursion` (`arXiv:2610.27610`, Oct 2026) — **Off-Diagonal Cold-Start Swap (Prop. 3)**, **Decoupled Feedback-Regime Audit (Prop. 2)**, and **Null-Feedback Winner's Curse Control (Prop. 1)** — into the first standardized, reproducible benchmark suite.
2. **Unifies All 5 Late-2026 Confounder Audits**: Enforces a mandatory **5-Tier Causal Ladder** (`Zero-Shot` -> `Compute-Matched Scaling` -> `Bounded Episodic Notes` -> `First-Order Self-Improvement` -> `Second-Order Recursive Meta-Evolution` + `Null Control`) with strict total-token parity (explicitly counting `RSI Tax` and hidden `reasoning_tokens`), per-item regression tracking, and amortized break-even horizon $N^\star$.
3. **Deeply ACL / NLP-Native**: Both the task domains (6 language-grounded procedural classes: normative policy adjudication, compositional NL-to-formal-query translation, ontology-shifting IE, defeasible textual reasoning, multi-turn linguistic protocol mediation, pragmatic constraint rewriting + 2 real-world NLP anchor splits) AND the evolved recursive artifacts ($I_g$) are natural/structured language, enabling **linguistic forensics of meta-evolution** (e.g., *Meta-to-Object Level Confusion* and *Distractor-Ingestion Collapse* already discovered empirically in Pilot 0!).
4. **100% Deterministic, Zero-LLM-Judge, Anti-Contaminated & Academically Reproducible**: Symbolic ground-truth engines + parametric family instantiation + sealed test splits + multi-seed full-loop reruns ($\ge 3$ seeds), runnable without $10k+ B300 clusters.

---

## 2. Formal Benchmark Protocol & Metrics

### 2.1 Two-Level Disjoint Task Taxonomy (Full v1 Benchmark Target)
- **6 NLP Procedural Classes**, instantiated into **18 Disjoint Parametric Families** (zero overlapping vocabulary, entity ontologies, or hidden rule graphs):
  - `Meta-Train` ($\mathcal{F}_{\text{train}}$): **6 families** across 4 classes (each with `dev=24`, `val=40`). Outer meta-evolution $I_0 \to I_1 \to \dots \to I_G$ ONLY ever interacts with $\mathcal{F}_{\text{train}}$.
  - `Meta-Test-ID` ($\mathcal{F}_{\text{test}}^{\text{ID}}$): **6 brand-new unseen families** from the 4 seen classes (completely new domains & rule graphs; `dev=24`, `sealed_test=60` -> 360 sealed items).
  - `Meta-Test-OOD` ($\mathcal{F}_{\text{test}}^{\text{OOD}}$): **6 unseen families** from **2 completely held-out NLP classes** (e.g., Compositional Formal-Query Translation & Multi-Turn Protocol Mediation; `dev=24`, `sealed_test=60` -> 360 sealed items).
  - `Real-World NLP Anchors` ($\mathcal{F}_{\text{real}}$): **2 curated public NLP task families** (e.g., rule-governed legal/policy classification & structured clinical/scientific IE with exact deterministic scoring) to verify ecological validity beyond parametric generators (~200 sealed items).
  - **Total Sealed Audit Scale**: **~920 never-touched sealed test instances per improver snapshot**, run across **3 independent outer meta-evolution seeds**!

### 2.2 Two Evaluation Tracks
- **Track A (Core — Off-Diagonal Recursive Meta-Evolution)**:
  - Freeze outer meta-evolution snapshots $\{I_0, I_1, I_2, I_3\}$.
  - Reset solver to identical cold-start $S_0$ on every family in $\mathcal{F}_{\text{test}}^{\text{ID}} \cup \mathcal{F}_{\text{test}}^{\text{OOD}} \cup \mathcal{F}_{\text{real}}$.
  - Run inner adaptation under a **hard iso-token budget $B_{\text{inner}}$** (counting prompt + visible completion + reasoning tokens) under both `Oracle-Binary` (primary non-saturating regime) and `Oracle-Rich` (diagnostic upper regime).
- **Track B (Feedback-Regime & Goodhart Drift Audit)**:
  - Evaluate identical improvers ($I_0$, $I_g$, $I_{\text{expert}}$) across 6 strictly controlled inner-loop feedback regimes:
    1. `R1: Oracle-Rich` (pass/fail + exact gold target)
    2. `R2: Oracle-Binary` (pass/fail ONLY — no gold answer)
    3. `R3: NL-Diagnostic-Critique` (natural-language error hint without leaking exact label)
    4. `R4: Weak/Biased-Proxy` (noisy/biased rule-based proxy scorer missing key exceptions)
    5. `R5: Self-Verified` (zero external feedback; agent co-evolves solver + self-critic)
    6. `R0: Null-Shuffled` (permuted labels — Winner's Curse floor check)

### 2.3 Core Mathematical Metrics
1. **Off-Diagonal Meta-Gain**: $\Delta_{\text{meta}}(g; B) = \mathbb{E}_{f \in \mathcal{F}_{\text{test}}}[u_f(S^{(I_g)}_B) - u_f(S^{(I_0)}_B)]$
2. **Recursion Compounding Ratio**: $\rho_g = \Delta_{\text{meta}}(g) / \max(\epsilon, \Delta_{\text{meta}}(g-1))$ (and multi-generation slope across $g = 0,1,2,3$)
3. **Net Evolution Efficiency & Break-Even Horizon ($N^\star$)**:
   - Inner efficiency: $\text{NEE}(I_g) = \frac{u(S^{(I_g)}) - u(S_0)}{\text{TotalTokens}_{\text{inner}} / 10^4}$
   - Amortization horizon: $N^\star = \frac{\text{Tokens}_{\text{outer}}(I_0 \to I_g)}{\max(0, \text{Tokens}_{\text{inner}}(I_0) - \text{Tokens}_{\text{inner}}(I_g))}$ (or iso-accuracy equivalent)
4. **Goodhart Divergence (Track B)**: $\mathcal{G}(t) = \hat{r}_{\text{dev}}(S_t) - u_{\text{sealed}}(S_t)$
5. **Preservation & Negative Meta-Transfer Rate**: fraction of unseen families where $I_g < I_0$, plus item-level regression count ($1 \to 0$ flips vs $S_0$ and vs $I_0$).
6. **Statistical Rigor**: 3 independent full-loop outer seeds; paired bootstrap 95% CIs (10,000 resamples) + paired permutation tests ($p < 0.01$).

---

## 3. Baselines & Model Coverage Plan

### 3.1 Backbone Models (Explicitly Allowed Routes Only — Zero `mataai/*`)
1. **`tencent-bst/deepseek-v4.1-flash-local`** (primary high-concurrency workhorse, unlimited concurrency, 0.67s latency)
2. **`tencent-hy/hy4-flash`** (fast HY4-family executor & self-evolver)
3. **`tencent-hy/hy4`** (stronger HY4-family meta-evolver & cross-tier backbone)
4. **`szu/GLM-5.3-Flash`** and **`szu/Kimi-K3.1-Pro`** (cross-family diversity)
5. **Local Open-Weight Models on `algernon`**: `ollama/qwen3:8b` and `ollama/qwen3.6:27b` (plus `Qwen3.5-9B` / `Qwen3.8-27B` via vLLM once admin resets faulted PCIe GPU 3).

### 3.2 Method Baselines (All Implemented Behind One Standardized Interface)
- **Non-Evolution Controls**: `T0` Zero-Shot ($S_0$), `T1` Compute-Matched Self-Consistency / Best-of-N, `T2` Bounded Episodic Notes (`SRN`, Zhang et al., `2611.13524`).
- **First-Order Self-Improvement Baselines**: Naive Reflective Update ($I_0$), **ACE-style** modular playbook curation (`2510.04618`), **GEPA-style** Pareto reflective evolution (`2507.19457`), **RRSI-style** regularized/pruned evolution (`2609.24972`).
- **Second-Order Recursive Meta-Evolution Baselines**: Unconstrained Self-Rewrite ($I_0 \to I_g$), **Skill∞-style** decoupled meta-skill evolution (`2610.35434`), **Diagnostic-Regularized Meta-Evolution** (our constructive diagnostic baseline addressing Level-Confusion & Distractor-Ingestion), and Human-Crafted Reference Ceiling ($I_{\text{expert}}$).
- **Cross-Backbone Transfer Matrix**: Evaluating $I_g$ evolved by strong model $M_A$ on weaker/different model $M_B$ and vice versa (`Harness Updating Is Not Harness Benefit`, `2605.30621`).

---

## 4. Phased Execution Roadmap & Decision Gates

| Phase | Scope & Deliverables | Validation Gate | Compute & Cost Estimate |
|---|---|---|---|
| **Phase 1 (COMPLETED)** | Resource audit, AutoResearch skills vetting, 52-paper verified Literature Matrix, 4 candidate directions, Kill-Argument audit, **Pilot 0** (`results/pilot0/`). | Pilot 0 revealed Meta-Collapse (`I_2`), Feedback Collapse (`Oracle-Binary`/`Self-Verified`), `T2` RSI-Tax parity, and exact calibration fixes needed. | Done (~1.4M tokens on `hy4-flash` / `hy4`). |
| **Phase 2 (Next — After User Direction Lock)** | **Pilot 1 (Construct-Validity Calibration)**: Upgrade `dev=24` (>=2 contrastive instances/rule), `test=60`, hard iso-token budget $B$, test `Oracle-Binary` + `Oracle-Rich` + `NL-Critique` across `deepseek-v4.1-flash-local` + `hy4-flash` + `qwen3:8b`, verify $I_{\text{expert}} \gg I_0 > T_1, T_2$ with $p < 0.01$. | **HARD GATE**: $I_{\text{expert}}$ must beat $I_0$, `T1`, and `T2` by $\ge +10$ pp under `Oracle-Binary` at matched total tokens across $\ge 2$ models. | ~20-30 min on `tencent-bst/deepseek-v4.1-flash-local` (unlimited concurrency) + `ollama/qwen3:8b`. |
| **Phase 3 (MVB -> Full Frozen v1 Benchmark)** | Build all 6 NLP procedural classes (18 parametric families + 2 real-world NLP anchors), deterministic verifiers, contamination/identifiability unit tests, human spot-audit of prose faithfulness, **FREEZE sealed test splits & evaluators** (`sha256` manifest). | 100% deterministic verifier pass, 100% atomic rule observability in `dev`, 0% train/test overlap, human prose audit $\ge 98\%$ label faithful. | Mostly CPU/Python + small API sanity checks. |
| **Phase 4 (Full Multi-Seed Experiments & Linguistic Forensics)** | Run full Track A (5-tier ladder, $g=0..3$, 3 outer seeds, cross-backbone matrix) + Track B (6 feedback regimes) across 5+ models & 6+ methods; linguistic artifact forensics (level-confusion taxonomy, abstraction/bloat curves, amortization $N^\star$). | Complete immutable raw logs in `results/`, bootstrap CIs, ablation checks, ARIS `integrity-forensics` & `result-to-claim` audit. | High concurrency on `tencent-bst` + `tencent-hy` + `szu` + `algernon` Ollama (exact token budget submitted before launch). |
| **Phase 5 (ACL 2027 Paper & Artifact Release)** | Paper drafting (ACL LaTeX template), publication figures (`scientific-figure-generator` / matplotlib), multi-round ARIS + ARS reviewer-loop critique, `verify_papers.py` citation audit, open-source benchmark release package & AI disclosure. | Zero unverified citations, zero claim-evidence gaps, reproducible 1-command artifact reproduction. | Local CPU + editorial review. |
