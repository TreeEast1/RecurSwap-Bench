<a name="recurswap-bench"></a>

![RecurSwap-Bench 封面，蓝色玻璃模块由一条橙色路径连接](assets/readme/cover.webp)

<div align="center">

# 面向大语言模型智能体的二阶递归自我改进评测

[项目动态](#project-news) · [评测协议](#protocol-zh) · [数据与评分](#data-zh) · [快速开始](#quickstart-zh) · [English](#english)

**v1.0.0**　·　**24 个任务族**　·　**1,000 道冻结测试题**　·　**确定性评分**

</div>

**智能体能否学会更好的改进方法，并把它迁移到新任务？** RecurSwap-Bench 在一组任务上演化改进器，再冻结并交换到另一组任务，检验从相同初始状态出发的求解器能否更好地适应新任务。基准同时考察反馈质量如何影响适应与迁移。

<a name="project-news"></a>

## News · 项目动态

| 动态 | 状态 |
| --- | --- |
| **论文** | **Coming soon** · 发布后补充论文链接与正式引用 |
| **全量实验结果** | **Coming soon** · 完整结果将开源发布 |
| **RecurSwap-Bench 正式创立** | **2026 年 12 月 2 日** · 公开评测协议、冻结数据和实验代码 |

<a name="protocol-zh"></a>

## 评测协议

**求解器**负责回答任务，**改进器**根据开发集上的反馈更新求解器的解题策略。一阶自我改进使用固定的改进器更新解题策略，二阶递归自我改进进一步更新改进器本身，例如改变它诊断错误、提出修订或筛选候选策略的方式。

### Track A · 跨任务冷启动交换

![跨任务冷启动交换流程：演化改进器，冻结并交换，在新任务上适应，最后确定性评分](assets/readme/cold-start-swap.webp)

**演化 → 冻结并交换 → 冷启动适应 → 留出集评分**

外层演化只使用 Meta-Train 任务族的 `dev` 和 `val`。进入 Meta-Test 后，每个任务族都从相同的初始求解器重新开始。基线改进器 $I_0$ 与演化后的改进器 $I_g$ 分别在该任务族的 `dev` 集上更新解题策略，再在冻结的 `test` 集上评分。两者使用相同的内层适应预算，留出分数之差衡量跨任务的改进收益。

| 层级 | 对照方法 | 评估内容 |
| --- | --- | --- |
| T0 | 零样本求解 | 初始求解能力 |
| T1 | 五次采样与自一致性投票（SC@5） | 增加推理采样的收益 |
| T2 | 容量受限的经验笔记 | 复用开发集经验的收益 |
| T3 | 固定改进器（`I0`、`ACE`、`ETGPO`、`RRSI`） | 一阶自我改进的收益 |
| T4 | 演化后的改进器（`TextSelf`、`HybridSelf`、`DiagReg`）及专家设计参考 | 改进机制的跨任务迁移 |

分析记录适应与测试的 token 用量，包括服务返回的 `reasoning_tokens`，并单独核算外层演化开销。分析脚本还追踪跨代变化、负迁移和逐题退步。

### Track B · 反馈条件与 Goodhart 差距

基准改变 **适应阶段** 可用的反馈，比较开发集反馈下的分数与固定测试集上的确定性分数。两者的差值用于观察代理反馈与留出表现的偏离。

| 反馈条件 | 适应阶段可用信号 |
| --- | --- |
| `Oracle-Rich` | 判定结果，失败时给出标准答案 |
| `NL-Diagnostic` | 判定结果，失败时给出自然语言诊断提示 |
| `Oracle-Binary` | 二元通过或失败信号 |
| `Weak-Noisy-Proxy` | 基于扰动标签生成的带噪反馈 |
| `Self-Verified` | 模型对开发集答案的自评与评语 |
| `Null-Shuffled` | 基于打乱标签的对照反馈 |

最终评分始终使用确定性验证器。文本审计还检查演化后的改进器是否出现指令膨胀、角色混淆、改进层级混淆或训练域术语泄漏。

<a name="data-zh"></a>

## 数据与评分

| 划分 | 任务族 | Meta-Test 测试题 | 内容 |
| --- | ---: | ---: | --- |
| `Meta-Train` | 4 | — | 医学、法律、金融、自然科学，用于外层演化 |
| `Meta-Test-ID` | 8 | 400 | 同一组领域中的新规则与新任务族 |
| `Meta-Test-OOD` | 6 | 300 | 结构化信息抽取、叙事分析、古典语文学、语用推理与 Policy-DSL 语义解析 |
| `Meta-Test-Real` | 6 | 300 | 来自 LegalBench（2 个任务族）、ContractNLI、PubMedQA、Twitter Financial News Sentiment 和 TweetEval 的公开 NLP 任务 |

主要指标为精确匹配（EM）。结构化任务另有部分得分，JSON 按字段判分，Policy-DSL 按解析后的语法结构判分。[冻结清单](benchmark/data/v1/MANIFEST.json)记录各任务族的数据来源、样本数及 `dev` 和 `test` 的 SHA-256 校验值。公开 NLP 样例用于测试改进器在本协议下的迁移表现，其基础模型预训练暴露情况未知。

<a name="quickstart-zh"></a>

## 快速开始

克隆仓库后，可离线查看实验入口的帮助并校验冻结数据。

```bash
git clone https://github.com/TreeEast1/RecurSwap-Bench.git
cd RecurSwap-Bench
python3 experiments/run_full_suite.py --help
```

<details>
<summary>离线校验冻结数据（SHA-256）</summary>

下列命令读取已提交的 JSON 文件并验证数据快照。

```bash
python3 - <<'PY'
import json
from pathlib import Path

from benchmark.families.common import sha256_json

data_dir = Path('benchmark/data/v1')
manifest = json.loads((data_dir / 'MANIFEST.json').read_text(encoding='utf-8'))
assert sha256_json(manifest['families']) == manifest['manifest_sha256']
for name, entry in manifest['families'].items():
    family = json.loads((data_dir / f'{name}.json').read_text(encoding='utf-8'))
    assert sha256_json(family['dev']) == entry['dev_sha256'], name
    assert sha256_json(family['test']) == entry['sealed_test_sha256'], name
print(f"Verified {len(manifest['families'])} task families.")
PY
```

</details>

重新运行模型实验需要访问相应的模型服务。使用独立的工作副本运行[实验入口](experiments/run_full_suite.py)，以保留已发布的检查点。

| 命令参数 | 实验 |
| --- | --- |
| `stage_meta` | 在 Meta-Train 上生成各代改进器快照 |
| `stage_e1` | 在全部 20 个 Meta-Test 任务族上比较五级方法与跨代迁移 |
| `stage_e2_e3` | 在 12 个任务族上评估多模型表现与跨基础模型迁移 |
| `stage_e4_trackb` | 在 8 个任务族上对照六种反馈条件 |
| `stage_e5_div` | 在 12 个任务族上分析训练领域多样性的影响 |
| `stage_e6_pareto` | 在 8 个任务族上分析预算与表现的权衡 |

在工作副本中安装 `numpy` 和 `matplotlib` 后，运行 `python3 analysis/analyze_all.py`，即可用已保存的实验结果生成统计汇总和图表。

[评测引擎](benchmark/engine.py) · [冻结数据](benchmark/data/v1/) · [分析脚本](analysis/analyze_all.py) · [已公开的阶段性产物](results/) · [AI 使用披露](paper/AI_DISCLOSURE.md)

---

<a name="english"></a>

## English

**A benchmark for second-order recursive self-improvement in language-model agents.**

RecurSwap-Bench asks whether an agent can improve the mechanism it uses to learn from feedback. A *solver* answers task instances. An *improver* uses development feedback to update the solver's strategy. First-order self-improvement uses a fixed improver, while second-order self-improvement updates the improver itself.

### News

| Update | Status |
| --- | --- |
| **Paper** | **Coming soon** · The paper and formal citation will be added upon release |
| **Full experimental results** | **Coming soon** · The complete results will be released publicly |
| **RecurSwap-Bench launched** | **December 2, 2026** · Evaluation protocol, frozen data, and experiment code made public |

### Evaluation protocol

- **Track A · Off-diagonal cold-start swap.** Evolve the improver using only Meta-Train `dev` and `val` data. Freeze the resulting snapshot and swap it into each held-out task family. Start from the same initial solver, adapt on the new family's `dev` set under a shared inner token budget, then compare the original and evolved improvers on the family's frozen `test` set.
- **Five-tier comparison.** T0 is zero-shot solving, T1 is five-sample self-consistency, T2 is bounded experience notes, T3 is first-order adaptation with a fixed improver, and T4 is transfer with evolved improvers plus an expert-designed reference. Token accounting records provider-reported reasoning tokens and separates the cost of outer evolution from inner adaptation and test inference.
- **Track B · Feedback and Goodhart gap.** Compare six development feedback conditions: rich oracle feedback, natural-language diagnostics, binary oracle feedback, noisy proxy feedback, model self-verification, and shuffled-label feedback. The gap between the development feedback score and deterministic test accuracy measures their divergence. The benchmark also audits the evolved improver text for instruction bloat, role and level confusion, and training-domain terminology leakage.

### Data and scoring

| Split | Families | Meta-Test items | Scope |
| --- | ---: | ---: | --- |
| `Meta-Train` | 4 | — | Medicine, law, finance, and natural science |
| `Meta-Test-ID` | 8 | 400 | New task families in the same domains |
| `Meta-Test-OOD` | 6 | 300 | Structured information extraction, narratology, philology, pragmatics, and Policy-DSL semantic parsing |
| `Meta-Test-Real` | 6 | 300 | Public NLP tasks from LegalBench (2 families), ContractNLI, PubMedQA, Twitter Financial News Sentiment, and TweetEval |

Exact match is the primary metric. Structured tasks also receive deterministic partial credit. The [frozen manifest](benchmark/data/v1/MANIFEST.json) records split sizes, sources, and SHA-256 digests for the development and test splits. Exposure to the public NLP examples during backbone pretraining is unknown.

### Getting started

Run `python3 experiments/run_full_suite.py --help` from the repository root to inspect the experiment stages. The [quickstart](#quickstart-zh) includes a read-only, offline integrity check for all 24 families. Running model experiments requires access to the configured model services. With `numpy` and `matplotlib` installed, run `python3 analysis/analyze_all.py` in a separate working copy to regenerate summary statistics and figures from saved results.

[Evaluation engine](benchmark/engine.py) · [Frozen data](benchmark/data/v1/) · [Experiment runner](experiments/run_full_suite.py) · [Analysis script](analysis/analyze_all.py) · [Available artifacts](results/) · [AI-use disclosure](paper/AI_DISCLOSURE.md) · [返回中文](#recurswap-bench)
