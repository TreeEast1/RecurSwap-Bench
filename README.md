# RecurSwap-Bench

**Off-Diagonal Second-Order Recursive Self-Improvement & Feedback-Degradation Benchmark for Language Agents (ACL 2027)**

`RecurSwap-Bench` is a reproducible, deterministic, compute-controlled benchmark designed to isolate **genuine second-order recursive self-improvement (RSI)**—where an agent improves its own improvement operator ($I_0 \to I_g$) rather than merely memorizing task-specific rules, inflating test-time compute, or overfitting a fixed selection set.

## Key Design Pillars

1. **Off-Diagonal Cold-Start Improver Swap**: Meta-evolution runs strictly on 4 disjoint Meta-Train families (`Medicine`, `Law`, `Finance`, `Natural Science`). Frozen evolved meta-improvers $(I_g, C_g)$ are then swapped onto **20 completely unseen Meta-Test families** (`1,000` SHA-256 sealed test items: 8 ID procedural families, 6 OOD structural/linguistic families spanning 4-field JSON IE, literary narratology, classical philology, diplomatic pragmatics, and executable Policy-DSL semantic parsing, plus 6 real-world public NLP datasets from LegalBench, ContractNLI, PubMedQA, Financial News, and TweetEval).
2. **5-Tier Causal Attribution Ladder**: Under strict cumulative token parity (counting prompt, completion, and hidden reasoning tokens), separates zero-shot (`T0`), inference scaling (`T1` SC@5), bounded episodic notes (`T2`), first-order self-improvement (`T3`: Naive $I_0$, ACE, ETGPO, RRSI), and second-order meta-evolution (`T4`: TextSelf, HybridSelf, DiagReg, Human Expert ceiling).
3. **Track B Feedback-Regime & Goodhart Audit**: Evaluates 6 information regimes (`Oracle-Rich`, `NL-Diagnostic`, `Oracle-Binary`, `Weak-Noisy-Proxy`, `Self-Verified`, `Null-Shuffled`) to quantify the Feedback Information Bottleneck and verifier-free Goodhart Hallucination ($\mathcal{G}$).
4. **ACL-Native Linguistic Forensics**: Automatically audits evolved natural-language meta-improver genomes for four structural failure modes: *Instruction Bloat*, *Recursive Role Conflation*, *Meta-to-Object Level Confusion*, and *Spontaneous Domain Leakage*.

## Repository Structure

```text
benchmark/
  build_benchmark.py       # Deterministic dataset builder & SHA-256 manifest sealer
  engine.py                # 5-tier causal ladder, 6 feedback regimes, outer meta-evolution & forensics
  llm_client.py            # OpenAI-compatible & Ollama client with cumulative token ledger
  families/                # 12 ID + 6 OOD procedural generators & 6 real-world NLP anchors
  data/v1/                 # Frozen RecurSwap-Bench v1.0 dataset + MANIFEST.json (SHA-256 verified)
experiments/
  run_full_suite.py        # Checkpointed multi-stage experiment runner (E1-E6)
analysis/
  analyze_all.py           # Paired bootstrap CIs, permutation tests, churn, Goodhart G, & plots
  make_sketches.py         # Wireframe layouts for sketch-guided architecture figures
literature/                # Verified arXiv corpus metadata, BibTeX (63 entries), literature matrix
results/v1/                # Immutable raw per-item evaluation results & 21 meta-evolution lineages
paper/                     # ACL 2027 LaTeX manuscript, figures, verification script, AI disclosure
```

## Reproducing Experiments

All benchmark splits are frozen in `benchmark/data/v1/` with SHA-256 digests in `benchmark/data/v1/MANIFEST.json`.

```bash
# 1. Verify or rebuild frozen benchmark splits (Python 3.9+ stdlib only)
python3 benchmark/build_benchmark.py

# 2. Configure an OpenAI-compatible API endpoint or local Ollama server
export OPENAI_API_KEY="<your-key>"

# 3. Run experimental stages (atomically checkpointed per family)
python3 experiments/run_full_suite.py stage_meta --which all
python3 experiments/run_full_suite.py stage_e1 --regime oracle_binary --workers 16
python3 experiments/run_full_suite.py stage_e4_trackb --workers 16
python3 experiments/run_full_suite.py stage_e5_div --workers 16
python3 experiments/run_full_suite.py stage_e6_pareto --workers 16
python3 experiments/run_full_suite.py stage_e2_e3 --models all

# 4. Recompute all statistics (10k paired bootstrap CIs, 5k permutation tests) & figures
python3 analysis/analyze_all.py
```

## Citation & Ethics

Every task family uses a deterministic Python verifier (zero LLM-as-a-judge). No credentials or private tokens are stored in this repository. See `paper/AI_DISCLOSURE.md` for full AI-assistance transparency documentation.
