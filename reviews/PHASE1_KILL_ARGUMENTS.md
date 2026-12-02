# Phase 1 Adversarial Review & Kill-Argument Stress Test (Simulated ACL 2027 Senior Area Chair)

Date: 2026-11-30  
Methodology: Adapted from ARIS `kill-argument` + `research-review` + Academic Research Skills ACL peer-review rubric.

Below are the **7 most lethal objections** a hostile ACL 2027 reviewer could raise against our Primary Direction (**RecurSwap-Bench**, Direction 1) and Backup Direction (**ProxyDrift-RSI**, Direction 2), together with honest failure criteria and concrete engineering/experimental countermeasures.

---

## Kill-Argument 1 (Existential Construct Risk — Direction 1)
**Reviewer Attack**: *"What if current LLM agents simply CANNOT perform second-order recursive self-improvement off-diagonal? If every model gets $\Delta_{\text{meta}} \approx 0$ (or negative), how do you prove your benchmark is measuring a real capability rather than being an impossible or poorly designed task?"*

- **Severity**: CRITICAL (instant reject if unaddressed).
- **Countermeasure (Mandatory)**:
  1. **Construct-Validity Existence Proof ($I_{\text{expert}}$ Ceiling)**: Every benchmark split MUST include an explicit, human-engineered, domain-general reference meta-improver $I_{\text{expert}}$ (e.g., structured causal failure contrast + minimal-diff rule extraction + regression-checked update gating, zero domain-specific rules hardcoded!) evaluated under the **exact same token budget $B$** as $I_0$ and self-evolved $I_g$.
  2. **Falsification Criterion**: If $I_{\text{expert}}$ does NOT outperform $I_0$ (naive reflection) AND $T_1$ (compute-matched Best-of-N) AND $T_2$ (bounded episodic notes) by a statistically significant margin (target $\ge +8$ pp) on unseen Meta-Test families, **the task family is invalid and MUST be redesigned or discarded before scaling!**
  3. **Scientific Value of Null/Negative Agent Results**: Once $I_{\text{expert}} \gg I_0$ is established on unseen families, if current frontier/open LLM agents achieve $\Delta_{\text{meta}} \le 0$ or collapse by generation 2, that is NOT a broken benchmark — it is a **landmark negative discovery** demonstrating that apparent RSI gains in prior literature fail true off-diagonal recursion!

---

## Kill-Argument 2 (Novelty / "Already Done by `Skill∞` + `Auditing the Product`" — Direction 1)
**Reviewer Attack**: *"Chen et al. (`2610.27610`) already defined Diagonal Non-Identification and the swap test. Tao et al. (`Skill∞`, `2610.35434`) and Wang et al. (`MetaSkill-Evolve`, `2607.05297`) already evolve meta-skills. Why is your benchmark needed?"*

- **Severity**: HIGH.
- **Sharp, Verifiable Counter-Argument**:
  - `Auditing the Product` (`2610.27610`) is strictly a **bibliometric audit + theoretical analysis** — it releases **zero benchmark, zero tasks, and zero agent runs**, explicitly calling for new off-diagonal benchmark designs in its Conclusion/Discussion.
  - `Skill∞` (`2610.35434`) and `MetaSkill-Evolve` (`2607.05297`) are **single-method papers** evaluated on pre-existing first-order coding/tool benchmarks (`SkillsBench`, `KernelBench`) with: (i) only one refinement step ($m_0 \to m^\star$, no multi-generation compounding/collapse curve), (ii) no unified 5-tier confounder ladder at matched total tokens (incl. RSI Tax & hidden reasoning tokens), (iii) no null-feedback Winner's Curse control, (iv) no cross-family OOD linguistic/procedural generalization matrix, and (v) explicit reliance on external oracle verifiers.
  - **Our Unique Contribution**: The **first standardized, multi-generation, compute-matched, NLP-grounded off-diagonal benchmark** operationalizing Proposition 3 + integrating the confounders from `HDA`, `The RSI Tax`, `Beneath the Surface`, and `Winner's Curse` into one reproducible diagnostic suite.

---

## Kill-Argument 3 (ACL / NLP Venue Fit — Direction 1)
**Reviewer Attack**: *"Recursive self-improvement of agents belongs at ICLR/ICML/NeurIPS, not ACL. Why should the Computational Linguistics / NLP community care?"*

- **Severity**: HIGH (common ACL desk-reject / weak-reject trigger for agent papers).
- **Countermeasure**:
  1. **NLP-Core Task Substance**: Every Language-Grounded Procedural Family (LPF) must be genuinely linguistic/semantic/discourse-rich (normative policy adjudication over natural text, compositional NL-to-formal semantic translation, ontology-driven IE, defeasible textual reasoning, pragmatic dialog protocols) — NOT toy gridworlds, math puzzles, or bash scripts!
  2. **NLP-Core Scientific Analysis (Language as Evolutionary Genome)**: Dedicate a core analysis section to **linguistic forensics of evolved meta-improvers $I_g$** — measuring abstraction vs. lexical memorization, causal vs. correlational failure-diagnosis discourse, instruction bloat vs. information-theoretic compression, and why models fail to *adhere* to self-written natural-language meta-instructions (connecting to `Harness Updating Is Not Harness Benefit` & instruction-following linguistics).
  3. **Feedback-Regime NLP Track**: Comparing scalar oracle rewards vs. **natural-language diagnostic critiques** directly studies language as a learning gradient (building on `GEPA` / `ACE`).

---

## Kill-Argument 4 (Compute/Token Cheating & Smuggling — Direction 1)
**Reviewer Attack**: *"When the agent rewrites its own improver $I_g$, it can trivially cheat by: (a) telling the inner solver to sample 10x more or write 2,000-token chains of thought, (b) memorizing meta-train answers inside $I_g$, or (c) overfitting to fixed prompt templates."*

- **Severity**: HIGH.
- **Engineering Guardrails**:
  1. **Hard Total-Token Budget $B$**: The benchmark harness strictly enforces a **cumulative token cap $B$** per unseen family (summing ALL inner adaptation calls + solver inference calls + **hidden `reasoning_tokens`**!). Any verbose $I_g$ or retry-heavy policy immediately exhausts $B$ and loses adaptation rounds or test coverage.
  2. **Zero-Overlap Formalism Disjointness**: Meta-Train and Meta-Test families have disjoint domain vocabularies, disjoint rule ontologies, and disjoint operator semantics — memorized facts/rules from Meta-Train have **zero** hit rate on Meta-Test (and actively waste context budget!).
  3. **Compute-Matched `T1` (Inference Scaling) & `T2` (Bounded Notes) Controls**: Every reported meta-gain $\Delta_{\text{meta}}$ is reported BOTH against $I_0$ AND against the best non-recursive baseline at identical total token budget $B$, plus the **Break-Even Horizon $N^\star$** accounting for outer meta-evolution RSI Tax!

---

## Kill-Argument 5 (Synthetic Task Realism / "Toy Puzzles" Attack — Directions 1 & 2)
**Reviewer Attack**: *"If your procedural language families are programmatically generated, reviewers will call them 'synthetic toy puzzles' detached from real-world NLP tasks."*

- **Severity**: HIGH.
- **Countermeasure (Hybrid Grounded-Parametric Design)**:
  - Do NOT rely on sterile synthetic algebra/cipher puzzles! Instead, construct **realistically grounded linguistic procedural tasks** built from authentic NLP task structures (e.g., clinical triage / insurance / editorial policy manuals, SQL/JSON/API query grammars over real schemas, multi-document fact-checking policies, legal/scientific IE schemas) where:
    - **Surface linguistic realizations** are diverse, natural, nuanced prose (with ambiguity, distractors, paraphrases, and pragmatic implicatures), AND
    - **Underlying compositional rule graphs & ground-truth adjudication** are exact, formally specified, and 100% deterministically verifiable in Python — giving us **both ecological NLP realism AND zero-contamination parametric family generation + zero-LLM-judge grading!**
  - Furthermore, include **at least 1–2 real-world public NLP dataset anchors** (e.g., adapted subsets of real policy/IE/semantic-parsing datasets under strict disjoint domain splits) as an **Ecological Validity Check** alongside the parametric families, proving that findings transfer from controlled families to real-world NLP corpora!

---

## Kill-Argument 6 (Circular LLM Generation / Evaluation Bias — Directions 1 & 2)
**Reviewer Attack**: *"If HY4/HY4Flash helps generate task prose AND is evaluated on the benchmark, won't there be self-preference or generator-family bias?"*

- **Severity**: HIGH.
- **Countermeasure**:
  1. **Programmatic + Template/Human-Verified Core**: Logical structures, hidden rule graphs, test labels, and exact evaluators are generated deterministically by symbolic Python code (zero LLM involvement in ground truth!).
  2. **Decoupled Multi-Model Evaluation**: Evaluate across **multiple distinct model families** (`HY4`, `HY4Flash`, `Qwen3-8B/27B` via Ollama/local, `DeepSeek-V4.1-Flash`, `GLM-5.3-Flash`, plus selected frontier models where budgeted). Never use an LLM judge as the primary score.
  3. **Human Audit Sample**: For any LLM-paraphrased natural-language surface text, run deterministic constraint-preservation validators AND log a manual human spot-audit verifying label faithfulness.

---

## Kill-Argument 7 (Statistical Power & High Variance Across Seeds — Directions 1 & 2)
**Reviewer Attack**: *"Meta-evolution runs have high stochastic variance (as shown by `PAST-Bench` where `+0.02` was smaller than run-to-run variance and `Winner's Curse` where `n=16` inflated scores by 13-20 pp). How will your benchmark have statistical power?"*

- **Severity**: MEDIUM-HIGH.
- **Countermeasure**:
  - Large **never-reused sealed test sets** per family (e.g., 60-100 sealed test items per family x 12-18 Meta-Test families = **1,000+ sealed audit evaluations per improver snapshot**!).
  - **Multiple independent outer meta-evolution seeds** ($\ge 3$ full-loop reruns per model/method, directly addressing `Auditing the Product`'s finding that 78% of RSI papers run only 1 loop!).
  - Paired bootstrap 95% confidence intervals and paired permutation tests on every headline delta.

---

## Verdict After Kill-Argument Audit

Direction 1 (**RecurSwap-Bench**) survives all 7 kill-arguments **IF AND ONLY IF** our immediate Pilot 0 empirically passes the **Construct-Validity Gate** ($I_{\text{expert}}$ decisively beats $I_0$, $T_1$, and $T_2$ on unseen linguistic procedural families at matched total tokens, AND the outer meta-evolution loop produces measurable, analyzable differentiation across $I_0, I_1, I_2$). If Pilot 0 falsifies this premise after principled refinement, we pivot cleanly to Direction 2 (**ProxyDrift-RSI**).
