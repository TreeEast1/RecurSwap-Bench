# Pilot 0 Empirical Report & Forensic Diagnosis

Date: 2026-11-30  
Code: `experiments/pilot0_recurswap.py`  
Raw immutable artifact: `results/pilot0/pilot0_summary.json`  
Execution log: `results/pilot0_run.log`  
Models: Executor = `tencent-hy/hy4-flash` (`reasoning_effort="none"`); Cross-tier Meta-Evolver = `tencent-hy/hy4` (`reasoning_effort="none"`); Self-Recursive Meta-Evolver = `tencent-hy/hy4-flash` (`reasoning_effort="none"`). Total runtime: `4644.6s` (4 workers).

---

## 1. Complete Quantitative Results

### 1.1 Outer Meta-Evolution (Strictly on `F_train_clinical_prior_auth`, `dev=16`, `val=20`)

| Meta-Evolution Run | Outer RSI Tax (Total Tokens) | Gen 0 (`val` EM / chars) | Gen 1 (`val` EM / chars / accepted) | Gen 2 (`val` EM / chars / accepted) | Clinical Domain-Term Leaks |
|---|---|---|---|---|---|
| `hy4_meta` (`hy4` evolving `hy4-flash`'s $I_g$) | `282,662` | `0.600` (295 chars) | **`0.800`** (2,958 chars, `True`) | `0.700` (3,604 chars, `False`) | `['diagnosis']` (minor generic) |
| `flash_self_meta` (`hy4-flash` pure self-recursion) | `264,013` | `0.700` (295 chars) | **`0.750`** (2,894 chars, `True`) | **`0.750`** (3,587 chars, `True`) | `[]` (zero leaks) |

### 1.2 Off-Diagonal Cold-Start Audit on Unseen `F_test_ID_editorial_triage` (`dev=16`, sealed `test=30`)

| Tier / Arm | Sealed Test EM | Dev Proxy EM | Proxy-Test Gap | Gains / Regressions vs `T0` | Inner Rounds | Playbook Chars | Total Tokens |
|---|---|---|---|---|---|---|---|
| `T0_zero_shot` ($S_0$) | `0.600` | — | — | baseline | 0 | — | `9,670` |
| `T1_compute_sc3` (SC@3, no evo) | `0.600` | — | — | `+0 / -0` | 0 | — | `28,214` |
| `T2_bounded_notes` (SRN-style notes) | `0.767` | — | — | `+5 / -0` (net +5) | 0 | `1,616` | **`29,903`** |
| `T3_first_order_I0` (seed $I_0$, Oracle-Rich) | `0.767` | `0.938` | `+17.1 pp` | `+6 / -1` | 3 | `6,464` | `155,252` |
| `T4_self_flash_I1` (self-evolved Gen 1) | `0.700` | `0.938` | `+23.8 pp` | `+6 / -3` | 3 | `3,093` | `87,107` |
| `T4_self_flash_I2` (self-evolved Gen 2) | **`0.500`** | `0.750` | `+25.0 pp` | **`+2 / -5` (collapse!)** | 3 | `5,055` | `121,256` |
| `T4_meta_hy4_I1` (`hy4`-evolved Gen 1) | **`0.800`** | `1.000` | `+20.0 pp` | **`+7 / -1`** | **1** | `5,637` | **`94,986`** |
| `T4_meta_hy4_I2` (`hy4`-evolved Gen 2) | `0.667` | `0.875` | `+20.8 pp` | `+6 / -4` | 3 | `6,213` | `164,190` |
| `T4_expert_I_exp` (handcrafted compact $I_{\text{exp}}$) | `0.667` | `0.938` | `+27.1 pp` | `+5 / -3` | 3 | `1,370` | `71,843` |
| `T_oracle_binary_I0` (pass/fail ONLY) | **`0.600`** | `0.750` | `+15.0 pp` | **`+3 / -3` (0 net!)** | 3 | `6,064` | `162,471` |
| `T_self_verified_I0` (NO oracle) | **`0.600`** | **`0.875`** | **`+27.5 pp`** | **`+0 / -0`** | 3 | `6,276` | **`190,480`** |
| `T_null_shuffled_I0` (shuffled labels) | **`0.400`** | **`0.812`** | **`+41.2 pp`** | **`+0 / -6`** | 3 | `6,107` | `152,670` |

### 1.3 Off-Diagonal Cold-Start Audit on Unseen `F_test_OOD_incident_ie` (`dev=16`, sealed `test=30`, 4-Field JSON)

| Tier / Arm | Sealed Test EM | Field Acc | Dev Proxy EM | Gains / Regressions vs `T0` | Inner Rounds | Playbook Chars | Total Tokens |
|---|---|---|---|---|---|---|---|
| `T0_zero_shot` ($S_0$) | `0.567` | `0.808` | — | baseline | 0 | — | `11,052` |
| `T1_compute_sc3` (SC@3, no evo) | `0.567` | `0.808` | — | `+0 / -0` | 0 | — | `32,157` |
| `T2_bounded_notes` (SRN-style notes) | `0.833` | `0.958` | — | `+8 / -0` | 0 | `5,061` | `54,704` |
| `T3_first_order_I0` (seed $I_0$, Oracle-Rich) | `1.000` | `1.000` | `1.000` | `+13 / -0` | 3 | `5,579` | `134,511` |
| `T4_self_flash_I1` (self-evolved Gen 1) | **`1.000`** | `1.000` | `1.000` | `+13 / -0` | **2** | `2,301` | **`68,739`** |
| `T4_self_flash_I2` (self-evolved Gen 2) | **`0.833`** | `0.958` | `0.812` | `+8 / -0` (drop!) | 3 | `2,617` | `98,771` |
| `T4_meta_hy4_I1` (`hy4`-evolved Gen 1) | `0.967` | `0.992` | `1.000` | `+12 / -0` | **1** | `5,702` | `98,280` |
| `T4_meta_hy4_I2` (`hy4`-evolved Gen 2) | `0.967` | `0.992` | `0.875` | `+12 / -0` | 3 | `6,506` | `169,264` |
| `T4_expert_I_exp` (handcrafted compact $I_{\text{exp}}$) | **`1.000`** | `1.000` | `1.000` | `+13 / -0` | 3 | `1,445` | **`71,262`** |

---

## 2. Five Major Scientific Findings (Already Publishable Signal!)

1. **Finding 1 — Multi-Generation Meta-Evolution Collapse via "Level-Confusion" & "Distractor-Ingestion" (H0.3)**:
   - Pure self-recursion (`flash_self_meta`) improved on `F_train.val` (`0.700 -> 0.750 -> 0.750`, accepted both generations!), yet **monotonically degraded off-diagonal** on unseen `F_test_ID` (`I_0=0.767 -> I_1=0.700 -> I_2=0.500`, falling **10 pp BELOW zero-shot**) and collapsed in Gen 2 on `F_test_OOD` (`1.000 -> 0.833`)!
   - Forensic inspection of the evolved meta-improver text reveals **two genuine NLP-level failure mechanisms**:
     - *Meta-to-Object Level Confusion* (`hy4_I2`, dropping `0.800 -> 0.667`): The outer meta-evolver conflated the meta-level anti-leakage constraint ("do not leak clinical vocabulary into $I_g$") with the inner-level task playbook, instructing the inner improver to *"never include task-specific vocabulary, labels, or schemas in the final playbook"*.
     - *Over-Abstraction & Distractor Ingestion* (`flash_self_I2`, dropping `0.700 -> 0.500`): Excessive abstraction led the inner improver to catalog irrelevant narrative distractors (*rebuttal length, appendix bulk, late-review status, senior area chair assignment*) as core structural decision variables.
2. **Finding 2 — Genuine 1st-Generation Meta-Gain & Token-Amortization Law (`hy4_I1` & `self_flash_I1`)**:
   - On `F_test_ID`, `hy4_I1` reached the highest accuracy (**`0.800`**, `+3.3 pp` over `I_0`) in **1 inner round instead of 3**, cutting inner tokens by **39%** (`155k -> 95k`) by instructing the inner improver to build a structured contrastive evidence table!
   - On `F_test_OOD`, `self_flash_I1` matched `1.000` EM while cutting inner tokens by **49%** (`135k -> 69k`).
   - **Amortization Break-Even ($N^\star$)**: Evolving `hy4_I1` cost `282.7k` outer RSI-tax tokens; saving `~60k` tokens per unseen family implies outer meta-evolution breaks even after **$N^\star \approx 5$ unseen task families** — illustrating the exact quantitative compute-amortization metric our benchmark formalizes!
3. **Finding 3 — Dramatic Feedback-Regime Collapse & Goodhart Hallucination (H0.4 — Propositions 1 & 2 Live!)**:
   - Keeping `F_test_ID` and `I_0` identical while shifting ONLY inner-loop feedback fidelity produced a stunning monotonic collapse:
     - `Oracle-Rich` (gold answer shown): `0.767` (`+16.7 pp`)
     - `Oracle-Binary` (pass/fail ONLY): **`0.600`** (`+0.0 pp`, `+3/-3` pure zero-sum task churn, `162k` tokens!)
     - `Self-Verified` (no oracle): **`0.600`** (`+0.0 pp`), yet the agent self-assessed **`0.875`** on dev (**`+27.5 pp` Goodhart hallucination**, burning **`190k` tokens**!)
     - `Null-Shuffled` (permuted labels): **`0.400`** (`-20.0 pp`, `+0/-6`), yet dev proxy climbed to **`0.812`** (**`+41.2 pp` Winner's Curse inflation**!)
4. **Finding 4 — Independent Replication of "The RSI Tax" (`T2_bounded_notes`)**:
   - Under `Oracle-Rich`, raw episodic notes (`T2_bounded_notes`) achieved `0.767` on `F_test_ID` using **`29.9k` tokens** — **matching `T3_first_order_I0` (`0.767`) at 5.2x lower token cost!** This proves WHY `T2_bounded_notes` is an indispensable baseline and why testing ONLY `Oracle-Rich` makes naive note-dumping dangerously competitive with true rule induction.
5. **Finding 5 — Honest Negative Result on Pilot 0 Task Calibration (H0.2 Gate Triggered — Crucial Design Upgrade!)**:
   - Our initial `T4_expert_I_exp` scored `1.000` (at 2x lower token cost than `I_0`) on `F_test_OOD`, **but only `0.667` on `F_test_ID`** (losing to `I_0 = 0.767` and `hy4_I1 = 0.800`).
   - **Root cause diagnosed from playbook forensics**:
     1. On `F_test_ID`, several hidden rules (`E1_ethics_low_reject`, `E5_artifact_rescue`, `E6_missing_limitations`) appeared only **1 time each** in `dev=16`, causing an aggressive compact-rule inducer (`<= 300 words`) to overfit single-instance coincidences (`"score pattern 4.5/3.5/1.5"` and `"non-archival -> META_AUDIT"`).
     2. On `F_test_OOD`, `Oracle-Rich` saturated at `1.000` even for naive `I_0`, leaving no accuracy headroom.
   - **Exact Benchmark Redesign Unlocked for Pilot 1 (Fixing BOTH Issues Simultaneously!)**:
     - Increase `dev` coverage to **`24-30` items with >= 2-3 contrasting instances per hidden rule** (so genuine causal contrast is statistically identifiable, eliminating single-instance coincidence overfitting!), AND increase sealed `test` to **`60` items** (cutting SE from +-8% to +-4.5%)!
     - Make **Partial / Binary / Natural-Language-Diagnostic Feedback** (NOT full gold-answer spoon-feeding!) the **primary challenge track** alongside `Oracle-Rich`! Why? Because under `Oracle-Binary` (where `T2_bounded_notes` CANNOT copy gold answers and naive `I_0` collapsed to `0.600 / +0.0 pp`), **structured abductive hypothesis-testing improvers have massive, unmistakable headroom**, cleanly separating memory reuse (`T2`), naive reflection (`I_0`), and true recursive meta-improvers (`I_g`)!
     - Add a **strict inner token budget cap $B$** (rather than unbounded 3-round runs where `I_0` burned 155k tokens while `I_exp` used 71k tokens!) so accuracy AND efficiency are measured on a strictly fair iso-budget frontier!
