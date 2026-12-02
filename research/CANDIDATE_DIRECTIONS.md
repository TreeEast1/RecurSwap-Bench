# Candidate Benchmark Research Directions (ACL 2027 Main Conference)

Date: 2026-11-30  
Grounded in: 52 verified 2025-2026 papers (`literature/LITERATURE_MATRIX.md`)

---

## 0. Two High-Risk "Trap Directions" Explicitly Rejected After Novelty Check

Before proposing candidates, our ARIS-style `novelty-check` against October-November 2026 arXiv papers ruled out two intuitively appealing ideas that are now **substantially occupied**:

- **Trap A (Rejected): "Decomposing first-order harness-evolution gains into overfitting + test-time compute scaling + RSI token cost."**
  - *Why rejected*: Directly occupied by **Harness-Delta Attribution** (Ding & Durrett et al., `arXiv:2610.22466`, Oct 2026: 54% overfitting + 14% test-time scaling), **The RSI Tax** (Zhang et al., `arXiv:2611.13524`, Nov 2026: verification = 75-94% of token tax; simple bounded notes match Meta-Harness/EvoSkill/RRSI), and **The Winner's Curse** (Hu & Tang, `arXiv:2610.09239`, Oct 2026). We should **incorporate these as mandatory controls**, NOT claim them as our sole novelty.
- **Trap B (Rejected): "Evaluating first-order self-evolving agents on enterprise / office / personal-assistant / coding task streams with noise or regressions."**
  - *Why rejected*: Saturated by **GDPevo** (`2608.03764`), **PAST-Bench** (`2608.04003`), **RSE-Bench** (`2610.19910`), **EvoCowork** (`2610.14828`), **EvoLink-Bench** (`2611.34400`), **PATH-Bench** (`2608.01149`), **AgentStream** (`2608.00155`), **CLE** (`2610.33956`), and **Beneath the Surface** (`2611.07624`). Adding another first-order streaming benchmark would struggle on ACL novelty.

---

## 1. Four Candidate Benchmark Research Directions

### Direction 1 (RECOMMENDED PRIMARY): **RecurSwap-Bench** — An Off-Diagonal Benchmark for True Second-Order Recursive Self-Improvement in Language-Grounded Procedural Agents

- **Core Research Question**:
  > *Can LLM agents genuinely improve **how they improve** (their language-encoded meta-improver operator $I_g$) rather than merely accumulating domain knowledge ($S_t$) or inflating inference compute — and when evaluated off-diagonal on cold-start unseen linguistic/procedural formalisms at matched total token budgets, do second-order gains compound, transfer across domains/backbones, or collapse over generations?*
- **Scientific Anchor & Unoccupied White Space**:
  - Chen et al. (`Auditing the Product, Not the Recursion`, `arXiv:2610.27610`, Oct 2026) proved **Proposition 3 (Diagonal Non-Identification)**: along any single trajectory $(S_0, I_0) \to \dots \to (S_T, I_T)$, solver-state progress and improver-operator progress are mathematically non-identified. Across 114 RSI papers, **only 4 of 26 improver-gain claimants** ran a matched same-start swap, and **zero standardized benchmarks** operationalize off-diagonal second-order RSI evaluation.
  - Meanwhile, `Skill∞` (`2610.35434`) and `MetaSkill-Evolve` (`2607.05297`) proved that language-encoded meta-skills *can* be evolved, yet evaluated only single-step refinement on existing coding/terminal benchmarks without standardized off-diagonal multi-generation tests, total-token parity against scaling/memory ladders, or null-feedback controls.
- **Operationalization & Benchmark Architecture**:
  - **Domain (ACL-Native & Zero-LLM-Judge)**: **Parametric Language-Grounded Procedural Families (LPFs)** — 6 linguistic/semantic/symbolic task-family classes where each *family* $f$ specifies an unseen natural-language + structured rule system with hidden edge-case exceptions/precedence rules that can only be induced via feedback on a small `dev` stream and verified deterministically via an exact executable verifier on a sealed `test` split:
    1. *Normative Policy & Regulatory Text Adjudication* (precedence, exceptions, temporal overrides over natural-language cases)
    2. *Compositional Semantic / Formal-Query Translation* (mapping NL instructions into novel domain-specific formal languages verified by an exact interpreter)
    3. *Ontology-Shifting Structured Information Extraction* (extracting normalized JSON/relations under hidden canonicalization & conflict rules)
    4. *Non-Monotonic Textual Reasoning & Evidence Reconciliation* (multi-document claim verification under defeasible rules)
    5. *Stateful Multi-Turn Linguistic Protocol Mediation* (constraint-tracked dialog/tool state machines)
    6. *Compositional Linguistic Rule & Pragmatic Transformation* (systematic morphology/syntax/register/constraint rewriting verified by deterministic checkers)
  - **Meta-Train vs. Meta-Test Disjointness**: Outer meta-evolution ($I_0 \to I_1 \to \dots \to I_G$) runs ONLY on `Meta-Train` families $\mathcal{F}_{\text{train}}$. Frozen snapshots $\{I_0, I_1, \dots, I_G\}$ are then audited via **Off-Diagonal Cold-Start Swap**: solver state is wiped back to identical $S_0$, and each $I_g$ adapts $S_0$ on brand-new **ID-Unseen** families (new rule systems within seen classes) and **OOD-Unseen** families (entirely unseen classes!).
  - **Unified 5-Tier Causal Ladder (Strict Total-Token Parity incl. RSI Tax + Reasoning Tokens)**:
    - `T0`: Cold-Start Zero-Shot ($S_0$)
    - `T1`: Compute-Matched Inference Scaling ($S_0$ with Best-of-N / Self-Consistency matching total inner-adaptation + test tokens)
    - `T2`: Bounded Episodic Memory Reuse ($S_0 + M_t$, no policy/skill rewrite — inspired by `The RSI Tax`'s `SRN`)
    - `T3`: First-Order Self-Improvement (fixed seed improver $I_0$ evolving solver artifact $S_0 \to S^{(I_0)}$)
    - `T4`: Second-Order Recursive Meta-Evolution (self-evolved improver $I_g$ cold-started on $S_0 \to S^{(I_g)}$ for $g = 1..G$)
    - `T4-Expert`: Human-crafted upper-bound reference improver $I_{\text{expert}}$ (diagnostic ceiling proving construct validity!)
    - `T-Null`: Shuffled/Null-Feedback Control (directly quantifying Proposition 1 Winner's Curse inflation)
    - `T-XModel`: Cross-Backbone Improver Transfer (applying $I_g$ evolved by HY4 to HY4Flash / Qwen3 and vice versa)
  - **Formal Metrics**:
    - *Off-Diagonal Meta-Gain* $\Delta_{\text{meta}}(g) = \mathbb{E}_{f \in \mathcal{F}_{\text{test}}}[u_f(S^{(I_g)}) - u_f(S^{(I_0)})]$ at matched total token budget $B$
    - *Recursion Compounding Curve & Ratio* $\rho_g = \Delta_{\text{meta}}(g) / \max(\epsilon, \Delta_{\text{meta}}(g-1))$ (separates compounding, plateau, and multi-gen collapse)
    - *Net Evolution Efficiency (NEE)*: $\Delta_{\text{meta}}(g)$ per 10k total tokens (explicitly charging inner adaptation + reasoning tokens; plus amortized meta-training break-even horizon $N^\star$, i.e., how many unseen task families must be solved before outer meta-evolution pays off its RSI Tax!)
    - *Meta-Preservation / Negative Meta-Transfer Rate*: % of unseen families where $I_g$ degrades below $I_0$, plus per-item gain/regression asymmetry
    - *Linguistic Artifact Forensics*: quantitative NLP analysis of $I_g$'s language (specificity vs. domain-leakage, causal diagnostic operators vs. verbose prompt bloat, rule compression ratio).

---

### Direction 2 (RECOMMENDED BACKUP): **ProxyDrift-RSI** — Benchmarking Recursive Self-Improvement Under Decoupled, Weak, and Self-Verified Feedback Regimes

- **Core Research Question**:
  > *When an LLM agent must self-improve without an external deterministic unit-test oracle — using noisy natural-language critiques, weak proxy rubrics, or its own co-evolving internal verifier — can recursive self-improvement still produce genuine hidden-objective gains, or does it systematically degenerate into sycophantic Goodhart drift?*
- **Scientific Anchor & White Space**:
  - Directly operationalizes **Proposition 2 (Coupled Audits Inherit Development Bias)** from `Auditing the Product` (`2610.27610`) and addresses the #1 acknowledged limitation of `Skill∞` (`2610.35434`) and `MetaRSI` (`2609.06396`): *all current RSI benchmarks assume an exact oracle verifier inside the evolution loop*.
  - Distinct from `RSE-Bench` (`2610.19910`, which injects non-adversarial input/record noise while keeping native benchmark verifiers) and `SEABench` (`2609.35596`, which studies safety harms): here, **feedback fidelity itself is the independent variable** across 5 controlled regimes (`R1: Oracle-Diagnostic`, `R2: Oracle-Binary`, `R3: Noisy-NL-User-Critique`, `R4: Weak/Biased-Proxy-Judge`, `R5: Fully-Self-Verified Co-Evolution`), while a **sealed, exact, deterministic ground-truth evaluator** measures true capability alongside the agent's *self-perceived score*.
- **Key Metric**: **Goodhart Divergence Curve** $G(t) = \hat{r}_{\text{dev}}(S_t) - u_{\text{true}}(S_t)$ over evolution generations $t=1..T$, measuring when self-improving agents hallucinate progress while actually degrading on hidden truth.
- **Strengths & Synergy**: Super high ACL/NLP relevance (natural-language critique, self-verification, LLM-judge bias, specification gaming); lightweight and cleanly verifiable. **Strategic bonus**: Feedback-regime variation (`Oracle` vs. `NL-Critique` vs. `Self-Verified`) can ALSO be integrated as a dedicated **Diagnostic Track** inside Direction 1, OR promoted to standalone primary paper if Pilot 0 reveals that off-diagonal meta-evolution has too little signal across models!

---

### Direction 3: **ShiftUnlearn-Bench** — Non-Stationary Rule Drift, Epistemic Lock-In, and Selective Unlearning in Multi-Generation Self-Evolving Language Agents

- **Core Research Question**:
  > *When linguistic conventions, policy schemas, or factual constraints partially shift across generations (e.g., 70% preserved, 30% contradicted), do self-evolving agents suffer irreversible epistemic lock-in and negative transfer worse than stateless or memory-only baselines?*
- **Assessment**: Interesting NLP problem (belief revision, pragmatic convention drift), deterministic grading possible. **Major weakness**: Substantial conceptual overlap with `PATH-Bench` (`2608.01149`, interfering histories + forgetting/BWT), `PAST-Bench` (`2608.04003`, `Update` capability), `EvoLink-Bench` (`2611.34400`), and `Beneath the Surface` (`2611.07624`, regression analysis). High risk that ACL reviewers view it as an incremental extension of `PATH-Bench` + `PAST-Bench` rather than a new benchmark paradigm.

---

### Direction 4: **CompSys-Evo** — Testing Compositional Systematicity vs. Surface Patch Memorization in Self-Evolving Language Agents

- **Core Research Question**:
  > *When language agents self-evolve skills/prompts from experience, do they learn compositional linguistic abstractions that generalize to novel rule combinations and deeper nesting, or brittle lookup-table patches?*
- **Assessment**: Very high ACL/CL relevance (compositionality & systematicity!). **Major weakness**: Overlaps significantly with `GDPevo` (`2608.03764`, which already introduces **rule hybridization** — atomic rules in train, recombined in test!) and `Topic-Disjoint GEPA` (`2610.12601`, prompt memorization vs. transfer). Much stronger as a **task-construction principle embedded inside Direction 1** (ensuring inner-loop generalization within every LPF family!) than as a standalone benchmark.

---

## 2. Multi-Dimensional Comparative Matrix (1-5 Scale; 5 = Best)

| Criterion | Dir 1: **RecurSwap-Bench** (Off-Diagonal 2nd-Order RSI) | Dir 2: **ProxyDrift-RSI** (Verifier-Free / Feedback Shift) | Dir 3: **ShiftUnlearn-Bench** (Rule Drift / Unlearning) | Dir 4: **CompSys-Evo** (Compositional Systematicity) |
|---|---|---|---|---|
| **Novelty (vs. Nov 2026 Lit)** | **5.0** (0 existing off-diagonal 2nd-order benchmarks) | **4.5** (orthogonal to RSE-Bench & SEABench) | 2.5 (close to PATH + PAST + EvoLink) | 3.0 (close to GDPevo rule hybridization) |
| **Scientific Significance** | **5.0** (solves Prop. 3 Diagonal Non-Identification) | **4.5** (solves Prop. 2 / Oracle bottleneck) | 3.5 | 3.5 |
| **Technical Depth** | **5.0** (formal swap matrix, amortization $N^\star$, 5-tier ladder) | **4.5** (Goodhart divergence + co-evolving verifier) | 3.5 | 4.0 |
| **Benchmark Validity** | **5.0** (exact deterministic verifier, zero leakage, matched tokens) | **4.5** (exact hidden audit vs. noisy/self inner loop) | 4.0 | 4.5 |
| **ACL / NLP Relevance** | **4.5** (NLP procedural domains + language-as-meta-program analysis) | **5.0** (NL critique, self-judging, specification gaming) | 4.0 | **5.0** |
| **Experimental Feasibility** | **4.5** (fast API/Ollama episodes; no heavy GPU fine-tuning) | **5.0** (very fast & cheap on HY4/HY4Flash/Qwen3) | 4.5 | 4.5 |
| **Reproducibility** | **5.0** (deterministic code verifiers, frozen seeds, low USD cost) | **5.0** | 4.5 | 5.0 |
| **ACL Main Pub Potential** | **5.0** (landmark paradigm-defining benchmark) | **4.5** (sharp empirical + methodological contribution) | 3.0 | 3.5 |
| **Time & Compute Cost** | **4.5** (moderate: outer+inner loops manageable via HY4Flash) | **5.0** (low-moderate) | 4.5 | 4.5 |
| **Weighted Overall** | **4.8 / 5.0 — PRIMARY** | **4.7 / 5.0 — BACKUP (and Track B option)** | 3.7 / 5.0 (Archive) | 4.1 / 5.0 (Absorb design into Dir 1) |

---

## 3. Strategic Recommendation & Decision Gate

- **Recommended Primary Direction**: **Direction 1 (`RecurSwap-Bench`)** — the first standardized, ACL-native, compute-matched, **off-diagonal benchmark for second-order Recursive Self-Improvement**, embedding **compositional rule hybridization** (from Dir 4's strength) inside each Language-Grounded Procedural Family, enforcing the **5-Tier Causal Ladder** (Zero-Shot -> Compute-Matched Scaling -> Memory Reuse -> First-Order -> Second-Order + Null Control), and optionally including a **Feedback-Regime Diagnostic Track** (`Oracle-Diagnostic` vs. `NL-Critique` vs. `Self-Verified`, borrowing the cleanest scientific insight from Dir 2!).
- **Recommended Backup Direction**: **Direction 2 (`ProxyDrift-RSI`)** — clean, ultra-feasible, and directly ACL-native if Pilot Experiments reveal that off-diagonal meta-evolution is too noisy/expensive to sustain multi-seed statistical power across models.
- **Empirical Decision Gate (Pilot 0 — Executing Next)**: Do NOT assume Direction 1's core construct holds! Immediately run a small, zero-risk Pilot 0 on `tencent-hy/hy4-flash` & `tencent-hy/hy4` to verify:
  1. Whether $I_{\text{expert}}$ achieves a clear, reproducible off-diagonal gain over $I_0$ and compute-matched scaling on unseen procedural-language families (proving **construct validity**);
  2. How agent-evolved $I_1$ (evolved on a disjoint Meta-Train family and cold-start swapped onto Meta-Test) behaves relative to $I_0$, $T_1$ (compute-matched Best-of-N), $T_2$ (memory reuse), and $I_{\text{expert}}$!
