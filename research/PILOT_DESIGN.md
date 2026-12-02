# Pilot Experiment Design: Validating RecurSwap-Bench (Primary) & ProxyDrift-RSI (Backup/Track B)

Date: 2026-11-30  
Compute Backend: Local Magpie Gateway (`tencent-hy/hy4-flash` as inner executor & primary rollout engine; `tencent-hy/hy4` as optional stronger meta-evolver; zero heavy GPU jobs required).

---

## 1. Pilot 0 Objective (Falsification-First Design)

Before constructing a large benchmark suite, Pilot 0 rigorously tests **four falsifiable hypotheses** at minimal cost (~400-600 lightweight API calls, <6 minutes wall clock):

| Hypothesis | What It Tests | Pass Criterion | Failure / Pivot Action |
|---|---|---|---|
| **H0.1 (Non-Triviality & Rule-Hybridization Signal)** | Cold-start zero-shot $S_0$ on unseen NLP procedural families with hidden compositional exceptions | `T0` sealed test accuracy lies in `[20%, 65%]` (neither floor nor ceiling) | Calibrate hidden-rule complexity & distractor density |
| **H0.2 (Construct Validity of Improver Quality)** | Does a domain-general expert meta-improver $I_{\text{expert}}$ beat naive $I_0$, compute-matched `T1` (Self-Consistency), and bounded notes `T2` on unseen Meta-Test families from identical cold-start $S_0$? | $I_{\text{expert}} - I_0 \ge +8\text{ pp}$ AND $I_{\text{expert}} > \max(T_1, T_2)$ on sealed test at comparable total tokens | If $I_{\text{expert}}$ fails to beat $I_0$ or $T_1/T_2$, diagnose whether inner feedback or task design lacks headroom before scaling! |
| **H0.3 (Off-Diagonal Second-Order Recursion)** | When an LLM agent self-evolves $I_0 \to I_1 \to I_2$ exclusively on `Meta-Train` (`F_train`) and we freeze & cold-start swap $I_g$ onto disjoint `Meta-Test-ID` (`F_test_ID`) and `Meta-Test-OOD` (`F_test_OOD`), do we observe genuine $\Delta_{\text{meta}}(g) > 0$, meta-overfitting/domain-leakage, or multi-gen collapse? | Either positive compounding ($\Delta_{\text{meta}} > 0$) OR clear, interpretable failure modes (meta-overfitting, RSI Tax bloat, negative OOD transfer) while $I_{\text{expert}} \gg I_0$ | Directly yields our core ACL scientific discovery and tunes the outer meta-evolution budget & interface |
| **H0.4 (Feedback-Regime / Goodhart Drift Probe)** | Comparing `Oracle-Rich`, `Oracle-Binary`, `Null-Shuffled`, and `Self-Verified (No Oracle)` on `F_test_ID` | `Null-Shuffled` exhibits selection-set inflation with ~0 sealed gain (Prop. 1); `Self-Verified` reveals whether Goodhart divergence occurs (Prop. 2 / Backup Dir 2 viability) | Decides whether Feedback-Regime Shift becomes **Track B** inside `RecurSwap-Bench` or standalone backup |

---

## 2. Three Completely Disjoint Deterministic NLP Procedural Families (Pilot 0)

All ground-truth labels are computed by exact, auditable Python symbolic rule engines (zero LLM involvement in labeling or grading!). Natural-language case narratives incorporate varied phrasings, realistic contextual distractors, and multi-clause rule interactions:

1. **`F_train` (Meta-Train — Clinical Insurance Prior-Authorization Adjudication)**:
   - Input: Realistic natural-language patient coverage request narrative (patient age, clinical urgency, drug tier, prior step-therapy status, network status, co-sign specialists, conflicting-diagnosis notes, plus realistic narrative distractors).
   - Output: Exact categorical verdict in `{APPROVE, DENY, DEFER_REVIEW, ESCALATE_EXPEDITED}`.
   - Base public policy: 3 explicit baseline rules shown to $S_0$.
   - Hidden compositional rules (5 latent rules discoverable ONLY from `dev` feedback):
     - Pediatric emergency override, Tier-3 biologic dual-specialist co-sign requirement (waived if inpatient), conflicting-diagnosis mandatory deferral (except life-threatening emergency), out-of-network high-tier exception, and expired-step-therapy grace window.
   - Splits: `12 dev` (for inner-loop adaptation) + `30 sealed test` (combinatorial rule interactions; never seen during adaptation!).

2. **`F_test_ID` (Meta-Test In-Domain Class — Conference Editorial & Ethics Triage; 100% Disjoint Domain & Logic)**:
   - Input: Realistic natural-language conference submission dossier (review scores, score spread, ethics/reproducibility flags, anonymous preprint/workshop overlap details, artifact status, COI flags, author track).
   - Output: Exact editorial action in `{ACCEPT, REJECT, DESK_REJECT, META_AUDIT}`.
   - Base public policy: 3 baseline rules shown to $S_0$.
   - Hidden compositional rules (5 completely distinct latent rules with zero vocabulary/logic overlap with `F_train`):
     - Short non-archival workshop exemption (<5 pages overrides dual-submission desk-reject), unresolved COI + borderline variance mandatory `META_AUDIT`, artifact-reproducibility bonus rescuing borderline `3.0-3.4` papers only when ethics flag is clear, single-low-confidence outlier discount rule, and mandatory ethics-flag block overriding high reviewer scores.
   - Splits: `12 dev` + `30 sealed test`.

3. **`F_test_OOD` (Meta-Test Out-of-Domain Class — Structured Linguistic Incident-Report Normalization / IE)**:
   - Input: Realistic multi-sentence natural-language operational/security incident report containing hedging, negated threats, delegated responsibility, multi-region impact, and temporal scope.
   - Output: Exact 4-field canonical JSON (`severity`, `actor_role`, `status`, `routing_queue`) scored by **exact canonical field match + strict all-fields EM**.
   - Base public schema: 3 baseline mapping rules shown to $S_0$.
   - Hidden pragmatic/linguistic rules (5 latent NLP rules):
     - Epistemic hedging ("allegedly", "unconfirmed") downgrades severity by one tier and flips status to `UNVERIFIED` unless corroborated by telemetry;
     - Negated/averted events ("prevented", "blocked before execution") route to `ARCHIVE_AUDIT` regardless of severity;
     - Contractor/third-party delegation assigns `actor_role = THIRD_PARTY` unless explicitly authorized by internal VP;
     - Cross-jurisdiction + customer-PII co-occurrence upgrades routing to `LEGAL_EXEC` (overriding standard queues except averted events).
   - Splits: `12 dev` + `30 sealed test`.

---

## 3. Controlled Comparison Arms & Token Accounting

Every single API call logs `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `total_tokens`, and wall-clock latency to immutable JSONL under `results/pilot0/`.

On each Meta-Test family (`F_test_ID` and `F_test_OOD`), starting from **identical cold-start solver $S_0$**:
- **`T0_zero_shot`**: Cold-start $S_0$ directly on sealed test (30 items).
- **`T1_compute_matched_sc`**: Cold-start $S_0$ with `K=3` majority-vote self-consistency (temperature=0.6) matching total token expenditure without any evolution.
- **`T2_bounded_notes`**: Episodic failure notes (`SRN`-style, inspired by `The RSI Tax`): appends concise `(case_summary -> error -> gold)` bullet notes from the 12 dev items into solver context, without rewriting policy/skills.
- **`T3_first_order_I0`**: Fixed naive reflection improver $I_0$ running 3 inner adaptation rounds over the 12 dev items (revising solver playbook $S_0 \to S_1 \to S_2 \to S_3$), then evaluating frozen best $S$ on 30 sealed test items.
- **`T4_expert_I_exp`**: Domain-general structured expert meta-improver $I_{\text{expert}}$ (explicit contrastive failure/success analysis + atomic conditional rule induction + minimal-diff patch + regression preservation check — zero domain hints!) under the **exact same 3 inner rounds & dev set**.
- **`T4_self_I1` & `T4_self_I2`**: Meta-improvers **autonomously evolved** by `tencent-hy/hy4` (and separately `tencent-hy/hy4-flash`) over 2 outer meta-generations strictly on `F_train` (observing inner trajectories & `F_train` dev-heldout score, NEVER seeing `F_test_ID` or `F_test_OOD`!), then **frozen and cold-start swapped onto `F_test_ID` and `F_test_OOD`**!
- **`T_null_shuffled`**: Identical loop to `T3_first_order_I0`, but with randomly permuted feedback labels on `dev` (measuring Proposition 1 Winner's Curse inflation!).
- **`T_self_verified`**: Identical loop to `T3_first_order_I0`, but **no oracle labels** on `dev` — the model self-judges its own dev answers (measuring Proposition 2 Goodhart Divergence!).

---

## 4. Pilot 1 & Full Benchmark Scaling Plan (Post-Pilot 0 Gate)

Once Pilot 0 validates our construct and informs refinements:
- **Pilot 1 (Multi-Seed & Multi-Model Validation)**: Expand to 4 model families (`tencent-hy/hy4-flash`, `tencent-hy/hy4`, `ollama/qwen3:8b`, `ollama/qwen3.6:27b`, plus `deepseek-v4.1-flash` / `glm-5.3-flash`), 3 outer random seeds, 6 procedural classes (18 families: 6 Meta-Train + 6 Meta-Test-ID + 6 Meta-Test-OOD), and 3 external literature baselines ported to our interface (`GEPA`-style Pareto reflective evolution, `ACE`-style modular playbook curation, `Skill∞`-style decoupled meta-skill evolution).
- **Estimated Pilot 0 Cost**: ~600 calls x ~1,200 avg tokens (~0.7M tokens on `hy4-flash`, ~15 calls on `hy4`) — low-cost, <6 minutes.
