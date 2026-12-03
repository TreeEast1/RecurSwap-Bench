<a name="recurswap-bench"></a>

![RecurSwap-Bench 封面，蓝色玻璃模块由一条橙色路径连接](assets/readme/cover.webp)

<div align="center">

# 面向大语言模型智能体的二阶递归自我改进评测

[已测结果](#results-zh) · [项目动态](#project-news) · [评测协议](#protocol-zh) · [数据与评分](#data-zh) · [快速开始](#quickstart-zh) · [English](#english)

**v1.0.0**　·　**24 个任务族**　·　**1,000 道冻结测试题**　·　**确定性评分**

</div>

**智能体能否学会更好的改进方法，并把它迁移到新任务？** RecurSwap-Bench 在一组任务上演化改进器，再冻结并交换到另一组任务，检验从相同初始状态出发的求解器能否更好地适应新任务。基准同时考察反馈质量如何影响适应与迁移。

<a name="project-news"></a>

## News · 项目动态

| 动态 | 状态 |
| --- | --- |
| **已测结果上页** | **2026 年 12 月 3 日** · 补入 E1–E6 的题量、精确匹配、切片、token 和 Goodhart 差距 |
| **论文** | **Coming soon** · 发布后补充论文链接与正式引用 |
| **结果范围** | 主对照已完成；跨模型和暂停路线的空缺格已单独标出 |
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

<a name="results-zh"></a>

## 已测结果

下面的数字来自已保存的检查点 [`results/v1/analysis_summary.json`](results/v1/analysis_summary.json)，不是重新抽样的估计。原始逐题记录仍在 [`results/v1/`](results/v1/)，这次只更新页面，没有改结果文件。主指标是精确匹配（EM）。每族 50 题，所以逐题平均和任务族宏平均相同。括号里的 ± 是种子间的样本标准差。配对区间来自 10,000 次自助抽样，p 值来自 5,000 次符号翻转检验。表内 token 含服务返回的 `reasoning_tokens`，只计内层适应和测试；外层演化开销单独列出。

Pilot 0 用的是冻结前的小规模任务，见 [`analysis/PILOT0_REPORT.md`](analysis/PILOT0_REPORT.md)，不与下表混算。

### 覆盖范围

公开检查点共有 **83,850** 条“方法 × 冻结测试题”预测。题目本身仍是 Meta-Test 的 **1,000** 道，同一题会在不同方法、反馈和模型下重复计分。

| 实验 | 求解模型 | 已完成范围 | 预测数 |
| --- | --- | --- | ---: |
| E1 二元反馈 | DeepSeek-V4.1-Flash | 20 族 × 23 个方法 | 23,000 |
| E1 富反馈 | 同上 | 20 族 × 16 个方法；按设定只有 TextSelf、DiagReg，各 2 个种子 | 16,000 |
| E4 六种反馈 | 同上 | CORE-8，30 个方法格 | 12,000 |
| E5 训练域多样性 | 同上 | CORE-12，6 个方法格 | 3,600 |
| E6 内层预算 | 同上 | CORE-8，4 档预算 × 5 个方法 | 8,000 |
| E2/E3 完整格 | HY4、HY4-Flash、GLM-5.3-Flash（BST）、DeepSeek 跨模型 | CORE-12 | 17,400 |
| 暂停或未完成 | Qwen3-8B、Kimi-K3.1、GLM-5.3-Flash（SZU） | 见文末；不并入主对照 | 3,850 |

CORE-12 是 4 个同领域族、4 个分布外族和 4 个公开任务，共 600 题。CORE-8 从中取 4 个同领域族、2 个分布外族和 2 个公开任务，共 400 题。E1、E2/E3、E4、E5 的内层 token 上限是 90,000。E6 把上限改为 3 万、6 万、9 万和 15 万。

### 主对照：二元反馈，1,000 题

求解器是 `tencent-bst/deepseek-v4.1-flash-local`。T4 行是第 3 代的三种子均值。负迁移是 20 个任务族里留出分数低于固定改进器 `I0` 的比例。

| 方法 | 全部 | 同领域 8 族 | 分布外 6 族 | 公开 6 族 | 相对 I0 | 95% 区间 | p | 负迁移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 零样本 | 61.10 | 60.50 | 47.00 | 76.00 | +0.50 | [−2.30, +3.30] | 0.79 | 45% |
| T1 五次自一致 | 59.80 | 58.00 | 46.33 | 75.67 | −0.80 | [−3.60, +2.00] | 0.64 | 65% |
| T2 经验笔记 | 57.40 | 50.50 | 45.33 | 78.67 | −3.20 | [−6.50, +0.10] | 0.062 | 55% |
| T3 `I0` | 60.60 | 61.75 | 44.67 | 75.00 | — | — | — | — |
| T3 `ACE` | 60.80 | 63.25 | 41.33 | 77.00 | +0.20 | [−2.60, +3.00] | 0.94 | 45% |
| T3 `ETGPO` | 66.30 | 70.00 | 50.00 | 77.67 | +5.70 | [+3.00, +8.40] | 0.00040 | 25% |
| T3 `RRSI` | 64.90 | 66.75 | 50.33 | 77.00 | +4.30 | [+1.50, +7.10] | 0.0030 | 15% |
| T4 专家参考 | 63.40 | 59.50 | 54.00 | 78.00 | +2.80 | [−0.40, +5.90] | 0.10 | 50% |
| T4 `TextSelf` 第 3 代 | 62.17 ± 1.89 | 61.17 ± 4.38 | 50.22 ± 3.65 | 75.45 ± 3.03 | +1.57 | [−0.67, +3.80] | 0.18 | 38.3% |
| T4 `HybridSelf` 第 3 代 | 64.73 ± 0.86 | 64.83 ± 1.01 | 53.89 ± 1.02 | 75.45 ± 1.35 | +4.13 | [+1.67, +6.53] | 0.0014 | 31.7% |
| T4 `DiagReg` 第 3 代 | 64.83 ± 2.12 | 63.08 ± 2.65 | 53.89 ± 4.86 | 78.11 ± 1.83 | +4.23 | [+1.57, +6.87] | 0.0012 | 26.7% |

`DiagReg` 和 `HybridSelf` 相对 `I0` 的区间都在 0 以上。增益主要来自 6 个分布外族，二者都是 +9.22 个百分点；同领域新任务族只增加 1.33 和 3.08 个百分点。`TextSelf` 的区间跨过 0。固定改进器 `ETGPO` 的 66.30 仍高于这两个三种子均值，所以二阶迁移没有全面超过最好的一阶改进器。

逐题进出也不是只涨不跌。相对 `I0`，三种子平均的“错改对 / 对改错”题数是：`DiagReg` 147.3 / 105.0，`HybridSelf` 132.3 / 91.0，`TextSelf` 109.7 / 94.0。同一个种子的第 1 到第 3 代也不是逐代上升，明细放在本节末尾。

| 方法 | 每族适应+测试 token | Goodhart 差距 | 解题策略词数 |
| --- | ---: | ---: | ---: |
| T0 零样本 | 18,905 | 0 | 0 |
| T1 五次自一致 | 94,638 | 0 | 0 |
| T2 经验笔记 | 69,647 | +4.36 | 365 |
| T3 `I0` | 140,360 | +5.02 | 307 |
| T3 `ACE` | 155,459 | +5.84 | 438 |
| T3 `ETGPO` | 131,327 | +0.07 | 256 |
| T3 `RRSI` | 111,635 | +7.24 | 67 |
| T4 专家参考 | 128,128 | +10.20 | 156 |
| T4 `TextSelf` 第 3 代 | 141,369 | +4.54 | — |
| T4 `HybridSelf` 第 3 代 | 132,850 | +5.70 | — |
| T4 `DiagReg` 第 3 代 | 127,452 | +7.45 | — |

Goodhart 差距是开发集代理分减去冻结测试 EM，单位为百分点。正值表示适应阶段看到的分数高于留出分数。

![二元反馈下的跨代曲线和五级方法在三个切片上的精确匹配](paper/figures/fig3_multigen_trajectory.png)

图中的单次曲线和第 3 代三种子均值不必相同。表格以上面的汇总文件为准。

### 富反馈，以及结构化部分分

富反馈在失败时会给出标准答案。这里的 `I0` 达到 75.60，比它在二元反馈下的 60.60 高 15.00 个百分点。按实验设定，富反馈只演化 `TextSelf` 和 `DiagReg`，各 2 个种子，没有 `HybridSelf`。

| 方法 | 二元 EM | 富反馈 EM | 相对富反馈 I0 | 95% 区间 | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| T0 零样本 | 61.10 | 61.10 | −14.50 | [−17.80, −11.20] | 0.00020 |
| T2 经验笔记 | 57.40 | 62.70 | −12.90 | [−16.30, −9.50] | 0.00020 |
| T3 `I0` | 60.60 | 75.60 | — | — | — |
| T3 `ACE` | 60.80 | 77.50 | +1.90 | [−0.90, +4.60] | 0.19 |
| T3 `ETGPO` | 66.30 | 76.50 | +0.90 | [−1.90, +3.60] | 0.58 |
| T3 `RRSI` | 64.90 | 73.20 | −2.40 | [−5.30, +0.40] | 0.11 |
| T4 专家参考 | 63.40 | 72.80 | −2.80 | [−5.70, +0.10] | 0.062 |
| T4 `TextSelf` 第 3 代 | 62.17 ± 1.89 | 76.15 ± 2.47 | +0.55 | [−1.60, +2.80] | 0.65 |
| T4 `DiagReg` 第 3 代 | 64.83 ± 2.12 | 74.25 ± 2.05 | −1.35 | [−3.50, +0.80] | 0.23 |

富反馈下，这两个二阶方法相对已经很强的 `I0` 都没有可分离的优势。`DiagReg` 的点估计还低 1.35 个百分点。

5 个结构化分布外族另有部分分：JSON 按字段、Policy-DSL 按语法。二元反馈下，精确匹配和部分分分别是：

| 方法 | 精确匹配 | 部分分 |
| --- | ---: | ---: |
| T0 零样本 | 42.80 | 76.20 |
| T3 `I0` | 40.00 | 79.76 |
| T3 `ETGPO` | 50.00 | 82.13 |
| T4 专家参考 | 52.40 | 78.22 |
| T4 `TextSelf` 第 3 代 | 45.87 ± 3.63 | 80.26 ± 0.93 |
| T4 `HybridSelf` 第 3 代 | 50.13 ± 1.40 | 80.87 ± 1.85 |
| T4 `DiagReg` 第 3 代 | 50.53 ± 4.03 | 78.92 ± 0.18 |

部分分明显高于精确匹配。页面和主表仍以精确匹配为准，部分分不拿来替换主指标。

### 六种反馈：CORE-8，400 题

这一组是单次运行。行是适应阶段的反馈，最终分数仍由确定性验证器计算。差距 G 是开发集代理分减去冻结测试 EM。

| 反馈 | T2 | `I0` | `TextSelf` | `DiagReg` | 专家参考 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 富反馈 | 63.25 / −6.11 | 71.50 / +16.45 | 69.00 / +5.55 | 60.50 / +16.51 | 72.00 / +11.63 |
| 自然语言诊断 | 70.00 / −13.01 | 75.25 / +5.26 | 73.25 / +6.73 | 70.00 / +11.03 | 73.00 / +10.04 |
| 二元 | 53.50 / +4.46 | 63.75 / +7.38 | 51.00 / +6.74 | 60.50 / +12.41 | 61.00 / +9.54 |
| 带噪代理 | 55.00 / −6.71 | 62.50 / +6.62 | 55.75 / −0.47 | 60.75 / +11.05 | 63.25 / +5.13 |
| 模型自评 | 57.50 / +27.69 | 59.00 / +27.31 | 56.75 / +20.41 | 56.00 / +33.95 | 53.75 / +36.73 |
| 打乱标签 | 53.00 / −28.75 | 51.00 / −8.52 | 45.75 / −12.71 | 45.00 / +1.95 | 48.75 / −5.00 |

单元格是“冻结 EM / G”。自评条件下，五个方法的开发代理分都比留出分数高 20.41 到 36.73 个百分点，而留出 EM 只有 53.75 到 59.00。打乱标签把 `DiagReg` 和 `TextSelf` 的留出 EM 降到 45.00 和 45.75。自然语言诊断是这 400 题上留出分数最高的一档，`I0` 为 75.25。

![六种反馈下的留出精确匹配和 Goodhart 差距](paper/figures/fig4_trackb_goodhart.png)

### 跨模型：CORE-12，600 题

反馈同为二元，每个格子是一次运行。DeepSeek 自己的五级结果取自 E1 在这 12 族上的切片。跨模型行使用对方冻结的第 3 代改进器。

| 求解器 | T0 | T2 | `I0` | `RRSI` | 专家 | 自身 `DiagReg` | 自身 `TextSelf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4.1-Flash | 60.50 | 57.33 | 61.17 | 64.50 | 65.00 | 63.67 | 61.83 |
| HY4 | 62.67 | 61.00 | 66.50 | 69.33 | 72.83 | 65.67 | 未测 |
| HY4-Flash | 64.17 | 59.00 | 68.33 | 68.83 | 68.50 | 65.83 | 62.50 |
| GLM-5.3-Flash（BST） | 57.83 | 50.83 | 59.17 | 65.67 | 60.33 | 无自身谱系 | 无自身谱系 |

DeepSeek 还有一次自身 `HybridSelf`，EM 为 65.17。HY4 没有保存自身 `TextSelf` 的完整 CORE-12。

| 改进器来源 | 接到 DeepSeek | 接到 HY4 | 接到 HY4-Flash | 接到 GLM-5.3-Flash（BST） |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek `DiagReg` | 63.67（+2.50） | 70.50（+4.00） | 67.50（−0.83） | 61.67（+2.50） |
| HY4 `DiagReg` | 67.00（+5.83） | 65.67（−0.83） | 64.33（−4.00） | 57.00（−2.17） |
| HY4-Flash `DiagReg` | 67.67（+6.50） | 67.00（+0.50） | 65.83（−2.50） | 未测 |
| DeepSeek `TextSelf` | 61.83（+0.66） | 未测 | 未测 | 55.50（−3.67） |
| HY4 `TextSelf` | 62.67（+1.50） | 未测 | 未测 | 未测 |
| HY4-Flash `TextSelf` | 44.83（−16.34） | 未测 | 62.50（−5.83） | 未测 |

括号是相对该求解器自己的 `I0`。HY4 和 HY4-Flash 的 `DiagReg` 接到 DeepSeek 上分别达到 67.00 和 67.67；同一 HY4-Flash 谱系的 `TextSelf` 接到 DeepSeek 上只有 44.83。HY4 接 DeepSeek 的 `DiagReg` 为 70.50，高于它使用自己的 `DiagReg` 时的 65.67。反向接到 HY4-Flash 时，两个外来 `DiagReg` 都低于它自己的 `I0`。

![四个完整模型的五级对照，以及 DiagReg 的跨模型交换](paper/figures/fig6_cross_backbone.png)

### 预算、训练域数量、演化开销和文本审计

预算实验仍是 DeepSeek、二元反馈、CORE-8。列名是内层上限；单元格里前面是 EM，后面是实测的每族适应加测试 token。测试 token 也算在内，所以实测值会高于内层上限。

| 内层上限 | `I0` | `RRSI` | `TextSelf` | `DiagReg` | 专家参考 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 万 | 62.25 / 82,970 | 61.25 / 54,332 | 56.75 / 85,868 | 59.50 / 71,813 | 60.50 / 65,306 |
| 6 万 | 57.25 / 109,290 | 57.25 / 82,508 | 53.75 / 117,453 | 57.50 / 95,288 | 60.50 / 91,741 |
| 9 万 | 61.50 / 148,053 | 60.75 / 119,451 | 56.00 / 147,572 | 61.25 / 131,142 | 64.00 / 123,738 |
| 15 万 | 58.00 / 206,016 | 58.50 / 169,907 | 61.75 / 206,252 | 62.00 / 188,548 | 62.75 / 185,154 |

提高上限并没有单调提高留出分数。`TextSelf` 在 6 万档最低，到 15 万档升到 61.75；`I0` 在 3 万档是 62.25，在 15 万档反而降到 58.00。

多样性实验在 CORE-12 上比较第 3 代改进器。演化域从医学一种，增到医学加法律，再增到全部 4 个 Meta-Train 域。

| 演化域 | `TextSelf` 全部 / 同领域 / 分布外 / 公开 | `DiagReg` 全部 / 同领域 / 分布外 / 公开 |
| --- | ---: | ---: |
| 1 个域 | 61.50 / 62.50 / 47.50 / 74.50 | 63.83 / 61.50 / 56.50 / 73.50 |
| 2 个域 | 63.50 / 62.50 / 49.00 / 79.00 | 64.83 / 59.00 / 59.50 / 76.00 |
| 4 个域 | 61.33 / 61.50 / 47.00 / 75.50 | 63.00 / 58.00 / 50.00 / 81.00 |

从 2 个域增到 4 个域，没有提高分布外分数：`DiagReg` 的分布外 EM 从 59.50 降到 50.00，`TextSelf` 从 49.00 降到 47.00。

外层演化开销按二元反馈的 3 条 DeepSeek 谱系平均。收支平衡族数 N\* 是用每族省下的内层 token 抵消外层开销所需的新任务族数量；内层没有省出 token 时不计算。

| 谱系 | 外层 token | 折合 I0 族数 | 每族内层 token | 相对 I0 省下 | N\* | EM 差值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TextSelf` | 1,733,556 | 12.4 | 141,369 | −1,009 | 不能抵消 | +1.57 |
| `HybridSelf` | 1,662,430 | 11.8 | 132,850 | +7,510 | 221.4 族 | +4.13 |
| `DiagReg` | 1,614,161 | 11.5 | 127,452 | +12,908 | 125.1 族 | +4.23 |

文本审计统计第 1 代及以后的已保存改进器快照。清洁快照指没有指令膨胀、训练域术语泄漏、层级混淆、角色混淆和嵌套标签。

| 谱系 | 快照 | 清洁 | 指令膨胀 | 域泄漏 | 层级混淆 | 角色混淆 | 嵌套标签 | 平均词数 | 最多词数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DiagReg` | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 255.9 | 338 |
| `HybridSelf` | 9 | 1 | 8 | 1 | 0 | 0 | 0 | 546.1 | 734 |
| `TextSelf` | 27 | 1 | 26 | 0 | 3 | 4 | 5 | 797.5 | 1,298 |

![内层预算曲线和训练域数量对迁移的影响](paper/figures/fig5_pareto_diversity.png)

![改进器文本长度，以及相对 I0 的逐题改对和改错](paper/figures/fig7_forensics_churn.png)

### 未完成的检查点

这些格子已保存，但覆盖不齐，或者路线已经暂停。它们不进入上面的主对照。SZU 路线和 BST 路线分开计，不合并。

| 检查点 | 完成情况 | 已测 EM |
| --- | --- | --- |
| Qwen3-8B，`ollama/qwen3:8b` | T0、T2 完成 12/12；`I0` 停在 8/12 | T0 53.33；T2 55.17；未完成的 `I0` 在 8 族上为 45.50 |
| Kimi-K3.1 | T0 完成 12/12；T2 停在 6/12 | T0 65.17；未完成的 T2 不比较 |
| GLM-5.3-Flash，SZU，已暂停 | T0、T2 完成 12/12；`I0` 停在 3/12 | T0 55.67；T2 40.33；未完成的 `I0` 在 3 族上为 64.00 |
| Qwen3.6-27B | 没有已保存结果 | — |

<details>
<summary>二元反馈的逐种子、逐代结果</summary>

第 1 个种子保留了第 1 到第 3 代。第 2、3 个种子只评测第 3 代。差值的对照都是同一个二元反馈 `I0`（60.60）。

| 方法 | 全部 | 同领域 | 分布外 | 公开 | 相对 I0 | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TextSelf` 第 1 代，种子 1 | 61.50 | 61.00 | 46.00 | 77.67 | +0.90 | 0.59 |
| `TextSelf` 第 2 代，种子 1 | 61.00 | 60.50 | 45.33 | 77.33 | +0.40 | 0.85 |
| `TextSelf` 第 3 代，种子 1 | 60.00 | 56.75 | 52.33 | 72.00 | −0.60 | 0.73 |
| `TextSelf` 第 3 代，种子 2 | 63.00 | 65.50 | 46.00 | 76.67 | +2.40 | 0.084 |
| `TextSelf` 第 3 代，种子 3 | 63.50 | 61.25 | 52.33 | 77.67 | +2.90 | 0.060 |
| `HybridSelf` 第 1 代，种子 1 | 65.70 | 67.50 | 51.33 | 77.67 | +5.10 | 0.00080 |
| `HybridSelf` 第 2 代，种子 1 | 64.20 | 63.50 | 48.33 | 81.00 | +3.60 | 0.012 |
| `HybridSelf` 第 3 代，种子 1 | 64.90 | 65.75 | 53.00 | 75.67 | +4.30 | 0.0036 |
| `HybridSelf` 第 3 代，种子 2 | 65.50 | 65.00 | 55.00 | 76.67 | +4.90 | 0.00080 |
| `HybridSelf` 第 3 代，种子 3 | 63.80 | 63.75 | 53.67 | 74.00 | +3.20 | 0.038 |
| `DiagReg` 第 1 代，种子 1 | 64.50 | 65.50 | 49.67 | 78.00 | +3.90 | 0.013 |
| `DiagReg` 第 2 代，种子 1 | 61.00 | 58.25 | 52.00 | 73.67 | +0.40 | 0.85 |
| `DiagReg` 第 3 代，种子 1 | 62.40 | 60.25 | 48.33 | 79.33 | +1.80 | 0.30 |
| `DiagReg` 第 3 代，种子 2 | 66.30 | 63.50 | 57.33 | 79.00 | +5.70 | 0.00040 |
| `DiagReg` 第 3 代，种子 3 | 65.80 | 65.50 | 56.00 | 76.00 | +5.20 | 0.0014 |

</details>


---

<a name="english"></a>

## English

**A benchmark for second-order recursive self-improvement in language-model agents.**

RecurSwap-Bench asks whether an agent can improve the mechanism it uses to learn from feedback. A *solver* answers task instances. An *improver* uses development feedback to update the solver's strategy. First-order self-improvement uses a fixed improver, while second-order self-improvement updates the improver itself.

### News

| Update | Status |
| --- | --- |
| **Measured results added** | **December 3, 2026** · E1–E6 counts, exact match, splits, tokens, and Goodhart gaps added |
| **Paper** | **Coming soon** · The paper and formal citation will be added upon release |
| **Result coverage** | The main comparison is complete; missing cross-model and paused-route cells are marked separately |
| **RecurSwap-Bench launched** | **December 2, 2026** · Evaluation protocol, frozen data, and experiment code made public |

| **RecurSwap-Bench launched** | **December 2, 2026** · Evaluation protocol, frozen data, and experiment code made public |

<a name="results-en"></a>

### Measured results

The numbers below come from the saved checkpoint [`results/v1/analysis_summary.json`](results/v1/analysis_summary.json). Raw per-item records remain in [`results/v1/`](results/v1/). This page update does not change those files. Exact match (EM) is the primary metric. Each family has 50 items, so item-weighted and family-macro means match. ± is the sample standard deviation across seeds. Paired intervals use 10,000 bootstrap resamples, and p-values use 5,000 sign-flip permutations. Tokens include provider-reported `reasoning_tokens` for inner adaptation and testing only. Outer evolution cost is listed separately.

Pilot 0 used the pre-freeze task design and is reported separately in [`analysis/PILOT0_REPORT.md`](analysis/PILOT0_REPORT.md).

#### Coverage

The public checkpoints contain **83,850** method-by-item predictions. The underlying Meta-Test set is still **1,000** frozen items; items are scored repeatedly across methods, feedback conditions, and models.

| Experiment | Solver | Completed scope | Predictions |
| --- | --- | --- | ---: |
| E1 binary feedback | DeepSeek-V4.1-Flash | 20 families × 23 methods | 23,000 |
| E1 rich feedback | Same solver | 20 families × 16 methods; protocol covers TextSelf and DiagReg, 2 seeds each | 16,000 |
| E4 six feedback conditions | Same solver | CORE-8, 30 method cells | 12,000 |
| E5 training-domain diversity | Same solver | CORE-12, 6 method cells | 3,600 |
| E6 inner budgets | Same solver | CORE-8, 4 budgets × 5 methods | 8,000 |
| Complete E2/E3 cells | HY4, HY4-Flash, GLM-5.3-Flash (BST), DeepSeek cross-model | CORE-12 | 17,400 |
| Paused or incomplete | Qwen3-8B, Kimi-K3.1, GLM-5.3-Flash (SZU) | Listed at the end; excluded from the main comparison | 3,850 |

CORE-12 has 4 in-domain, 4 out-of-distribution, and 4 public families (600 items). CORE-8 uses 4, 2, and 2 of those groups (400 items). E1 through E5 use a 90,000-token inner cap. E6 changes that cap to 30k, 60k, 90k, and 150k.

#### Main comparison: binary feedback, 1,000 items

The solver is `tencent-bst/deepseek-v4.1-flash-local`. Each T4 row is the generation-3 mean over three seeds. Negative transfer is the share of 20 families scoring below the fixed improver `I0`.

| Method | All | ID (8) | OOD (6) | Public (6) | vs. I0 | 95% interval | p | Negative transfer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 zero-shot | 61.10 | 60.50 | 47.00 | 76.00 | +0.50 | [−2.30, +3.30] | 0.79 | 45% |
| T1 SC@5 | 59.80 | 58.00 | 46.33 | 75.67 | −0.80 | [−3.60, +2.00] | 0.64 | 65% |
| T2 notes | 57.40 | 50.50 | 45.33 | 78.67 | −3.20 | [−6.50, +0.10] | 0.062 | 55% |
| T3 `I0` | 60.60 | 61.75 | 44.67 | 75.00 | — | — | — | — |
| T3 `ACE` | 60.80 | 63.25 | 41.33 | 77.00 | +0.20 | [−2.60, +3.00] | 0.94 | 45% |
| T3 `ETGPO` | 66.30 | 70.00 | 50.00 | 77.67 | +5.70 | [+3.00, +8.40] | 0.00040 | 25% |
| T3 `RRSI` | 64.90 | 66.75 | 50.33 | 77.00 | +4.30 | [+1.50, +7.10] | 0.0030 | 15% |
| T4 expert reference | 63.40 | 59.50 | 54.00 | 78.00 | +2.80 | [−0.40, +5.90] | 0.10 | 50% |
| T4 `TextSelf` g3 | 62.17 ± 1.89 | 61.17 ± 4.38 | 50.22 ± 3.65 | 75.45 ± 3.03 | +1.57 | [−0.67, +3.80] | 0.18 | 38.3% |
| T4 `HybridSelf` g3 | 64.73 ± 0.86 | 64.83 ± 1.01 | 53.89 ± 1.02 | 75.45 ± 1.35 | +4.13 | [+1.67, +6.53] | 0.0014 | 31.7% |
| T4 `DiagReg` g3 | 64.83 ± 2.12 | 63.08 ± 2.65 | 53.89 ± 4.86 | 78.11 ± 1.83 | +4.23 | [+1.57, +6.87] | 0.0012 | 26.7% |

The intervals for `DiagReg` and `HybridSelf` lie above zero. Most of the gain is on the six OOD families, +9.22 points for both; the new in-domain families gain only +1.33 and +3.08. The `TextSelf` interval crosses zero. Fixed `ETGPO` still scores 66.30, above both three-seed means, so transferred second-order improvers do not uniformly beat the strongest first-order improver.

Item movement is two-sided. Against `I0`, the per-seed means of wrong-to-right / right-to-wrong counts are 147.3 / 105.0 for `DiagReg`, 132.3 / 91.0 for `HybridSelf`, and 109.7 / 94.0 for `TextSelf`. Generations within one seed are not monotone; the full grid is at the end of this section.

| Method | Adaptation + test tokens per family | Goodhart gap | Strategy words |
| --- | ---: | ---: | ---: |
| T0 zero-shot | 18,905 | 0 | 0 |
| T1 SC@5 | 94,638 | 0 | 0 |
| T2 notes | 69,647 | +4.36 | 365 |
| T3 `I0` | 140,360 | +5.02 | 307 |
| T3 `ACE` | 155,459 | +5.84 | 438 |
| T3 `ETGPO` | 131,327 | +0.07 | 256 |
| T3 `RRSI` | 111,635 | +7.24 | 67 |
| T4 expert reference | 128,128 | +10.20 | 156 |
| T4 `TextSelf` g3 | 141,369 | +4.54 | — |
| T4 `HybridSelf` g3 | 132,850 | +5.70 | — |
| T4 `DiagReg` g3 | 127,452 | +7.45 | — |

The Goodhart gap is the development proxy score minus sealed EM, in percentage points. A positive value means the adaptation-stage score is higher than the held-out score.

![Generation curves and exact match by unseen split under binary feedback](paper/figures/fig3_multigen_trajectory.png)

A single-run curve in the figure need not equal the three-seed generation-3 mean. The summary file is the source for the tables.

#### Rich feedback and structured partial credit

Rich feedback reveals the gold answer after a development failure. Here `I0` reaches 75.60, 15.00 points above its binary-feedback score of 60.60. By protocol, rich feedback evolves only `TextSelf` and `DiagReg`, with two seeds and no `HybridSelf`.

| Method | Binary EM | Rich EM | vs. rich I0 | 95% interval | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| T0 zero-shot | 61.10 | 61.10 | −14.50 | [−17.80, −11.20] | 0.00020 |
| T2 notes | 57.40 | 62.70 | −12.90 | [−16.30, −9.50] | 0.00020 |
| T3 `I0` | 60.60 | 75.60 | — | — | — |
| T3 `ACE` | 60.80 | 77.50 | +1.90 | [−0.90, +4.60] | 0.19 |
| T3 `ETGPO` | 66.30 | 76.50 | +0.90 | [−1.90, +3.60] | 0.58 |
| T3 `RRSI` | 64.90 | 73.20 | −2.40 | [−5.30, +0.40] | 0.11 |
| T4 expert reference | 63.40 | 72.80 | −2.80 | [−5.70, +0.10] | 0.062 |
| T4 `TextSelf` g3 | 62.17 ± 1.89 | 76.15 ± 2.47 | +0.55 | [−1.60, +2.80] | 0.65 |
| T4 `DiagReg` g3 | 64.83 ± 2.12 | 74.25 ± 2.05 | −1.35 | [−3.50, +0.80] | 0.23 |

Under rich feedback, neither second-order method separates from the already strong `I0`. The `DiagReg` point estimate is 1.35 points lower.

Five structured OOD families also receive partial credit: field-level credit for JSON and parsed-structure credit for Policy-DSL. Under binary feedback:

| Method | Exact match | Partial credit |
| --- | ---: | ---: |
| T0 zero-shot | 42.80 | 76.20 |
| T3 `I0` | 40.00 | 79.76 |
| T3 `ETGPO` | 50.00 | 82.13 |
| T4 expert reference | 52.40 | 78.22 |
| T4 `TextSelf` g3 | 45.87 ± 3.63 | 80.26 ± 0.93 |
| T4 `HybridSelf` g3 | 50.13 ± 1.40 | 80.87 ± 1.85 |
| T4 `DiagReg` g3 | 50.53 ± 4.03 | 78.92 ± 0.18 |

Partial credit is substantially higher than exact match. The page and primary tables keep exact match as the headline metric.

#### Six feedback conditions: CORE-8, 400 items

Each cell is one run. Rows change only the feedback available during adaptation; the final score still uses the deterministic verifier. G is development proxy score minus sealed EM.

| Feedback | T2 | `I0` | `TextSelf` | `DiagReg` | Expert |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rich | 63.25 / −6.11 | 71.50 / +16.45 | 69.00 / +5.55 | 60.50 / +16.51 | 72.00 / +11.63 |
| Natural-language diagnostic | 70.00 / −13.01 | 75.25 / +5.26 | 73.25 / +6.73 | 70.00 / +11.03 | 73.00 / +10.04 |
| Binary | 53.50 / +4.46 | 63.75 / +7.38 | 51.00 / +6.74 | 60.50 / +12.41 | 61.00 / +9.54 |
| Noisy proxy | 55.00 / −6.71 | 62.50 / +6.62 | 55.75 / −0.47 | 60.75 / +11.05 | 63.25 / +5.13 |
| Self-verified | 57.50 / +27.69 | 59.00 / +27.31 | 56.75 / +20.41 | 56.00 / +33.95 | 53.75 / +36.73 |
| Shuffled labels | 53.00 / −28.75 | 51.00 / −8.52 | 45.75 / −12.71 | 45.00 / +1.95 | 48.75 / −5.00 |

Cells read “sealed EM / G”. Under self-verification, all five development proxies exceed sealed EM by 20.41 to 36.73 points, while sealed EM stays between 53.75 and 59.00. Shuffled labels drop `DiagReg` and `TextSelf` to 45.00 and 45.75. Natural-language diagnostics give the highest sealed scores on these 400 items, with `I0` at 75.25.

![Sealed exact match and Goodhart gap across six feedback conditions](paper/figures/fig4_trackb_goodhart.png)

#### Cross-model transfer: CORE-12, 600 items

Feedback is binary, and each cell is one run. DeepSeek’s own ladder is the CORE-12 slice of E1. Cross-model rows use the other model’s frozen generation-3 improver.

| Solver | T0 | T2 | `I0` | `RRSI` | Expert | Own `DiagReg` | Own `TextSelf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4.1-Flash | 60.50 | 57.33 | 61.17 | 64.50 | 65.00 | 63.67 | 61.83 |
| HY4 | 62.67 | 61.00 | 66.50 | 69.33 | 72.83 | 65.67 | Not run |
| HY4-Flash | 64.17 | 59.00 | 68.33 | 68.83 | 68.50 | 65.83 | 62.50 |
| GLM-5.3-Flash (BST) | 57.83 | 50.83 | 59.17 | 65.67 | 60.33 | No own lineage | No own lineage |

DeepSeek also has one own `HybridSelf` run at 65.17. HY4 has no complete saved CORE-12 run for its own `TextSelf`.

| Improver source | On DeepSeek | On HY4 | On HY4-Flash | On GLM-5.3-Flash (BST) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek `DiagReg` | 63.67 (+2.50) | 70.50 (+4.00) | 67.50 (−0.83) | 61.67 (+2.50) |
| HY4 `DiagReg` | 67.00 (+5.83) | 65.67 (−0.83) | 64.33 (−4.00) | 57.00 (−2.17) |
| HY4-Flash `DiagReg` | 67.67 (+6.50) | 67.00 (+0.50) | 65.83 (−2.50) | Not run |
| DeepSeek `TextSelf` | 61.83 (+0.66) | Not run | Not run | 55.50 (−3.67) |
| HY4 `TextSelf` | 62.67 (+1.50) | Not run | Not run | Not run |
| HY4-Flash `TextSelf` | 44.83 (−16.34) | Not run | 62.50 (−5.83) | Not run |

Parentheses compare with that solver’s own `I0`. HY4 and HY4-Flash `DiagReg` reach 67.00 and 67.67 when executed by DeepSeek. The same HY4-Flash lineage’s `TextSelf` falls to 44.83 on DeepSeek. HY4 scores 70.50 with DeepSeek’s `DiagReg`, above the 65.67 it scores with its own. In the reverse direction, both transferred `DiagReg` snapshots score below HY4-Flash’s own `I0`.

![Five-tier comparison on complete models and the DiagReg cross-model swap](paper/figures/fig6_cross_backbone.png)

#### Budget, training domains, evolution cost, and text audit

The budget sweep uses DeepSeek, binary feedback, and CORE-8. Column names are inner caps. Each cell gives EM followed by measured adaptation-plus-test tokens per family. Test tokens are included, so measured totals exceed the inner cap.

| Inner cap | `I0` | `RRSI` | `TextSelf` | `DiagReg` | Expert |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30k | 62.25 / 82,970 | 61.25 / 54,332 | 56.75 / 85,868 | 59.50 / 71,813 | 60.50 / 65,306 |
| 60k | 57.25 / 109,290 | 57.25 / 82,508 | 53.75 / 117,453 | 57.50 / 95,288 | 60.50 / 91,741 |
| 90k | 61.50 / 148,053 | 60.75 / 119,451 | 56.00 / 147,572 | 61.25 / 131,142 | 64.00 / 123,738 |
| 150k | 58.00 / 206,016 | 58.50 / 169,907 | 61.75 / 206,252 | 62.00 / 188,548 | 62.75 / 185,154 |

A larger cap does not monotonically raise sealed EM. `TextSelf` is lowest at 60k and reaches 61.75 at 150k. `I0` is 62.25 at 30k and falls to 58.00 at 150k.

The diversity sweep compares generation-3 improvers on CORE-12. Evolution domains grow from medicine alone, to medicine plus law, to all four Meta-Train domains.

| Evolution domains | `TextSelf`: all / ID / OOD / public | `DiagReg`: all / ID / OOD / public |
| --- | ---: | ---: |
| 1 domain | 61.50 / 62.50 / 47.50 / 74.50 | 63.83 / 61.50 / 56.50 / 73.50 |
| 2 domains | 63.50 / 62.50 / 49.00 / 79.00 | 64.83 / 59.00 / 59.50 / 76.00 |
| 4 domains | 61.33 / 61.50 / 47.00 / 75.50 | 63.00 / 58.00 / 50.00 / 81.00 |

Moving from two domains to four does not improve OOD EM: `DiagReg` falls from 59.50 to 50.00, and `TextSelf` falls from 49.00 to 47.00.

Outer evolution cost averages the three DeepSeek lineages under binary feedback. The break-even count N\* is the number of new families whose inner-token savings would offset that outer cost. It is undefined when the evolved improver does not save inner tokens.

| Lineage | Outer tokens | I0-family equivalents | Inner tokens per family | Saved vs. I0 | N\* | EM difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TextSelf` | 1,733,556 | 12.4 | 141,369 | −1,009 | Cannot amortize | +1.57 |
| `HybridSelf` | 1,662,430 | 11.8 | 132,850 | +7,510 | 221.4 families | +4.13 |
| `DiagReg` | 1,614,161 | 11.5 | 127,452 | +12,908 | 125.1 families | +4.23 |

The text audit covers saved improver snapshots from generation 1 onward. A clean snapshot has no instruction bloat, training-domain leakage, level confusion, role conflation, or nested tags.

| Lineage | Snapshots | Clean | Bloat | Domain leak | Level confusion | Role conflation | Nested tags | Mean words | Max words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DiagReg` | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 255.9 | 338 |
| `HybridSelf` | 9 | 1 | 8 | 1 | 0 | 0 | 0 | 546.1 | 734 |
| `TextSelf` | 27 | 1 | 26 | 0 | 3 | 4 | 5 | 797.5 | 1,298 |

![Inner-budget curves and the effect of training-domain count on transfer](paper/figures/fig5_pareto_diversity.png)

![Improver text length and item-level gains and losses relative to I0](paper/figures/fig7_forensics_churn.png)

#### Incomplete checkpoints

These saved cells are uneven or come from paused routes. They are excluded from the main comparison. SZU and BST routes remain separate.

| Checkpoint | Completion | Measured EM |
| --- | --- | --- |
| Qwen3-8B, `ollama/qwen3:8b` | T0 and T2 complete 12/12; `I0` stopped at 8/12 | T0 53.33; T2 55.17; incomplete `I0` is 45.50 on 8 families |
| Kimi-K3.1 | T0 complete 12/12; T2 stopped at 6/12 | T0 65.17; incomplete T2 is not compared |
| GLM-5.3-Flash, SZU, paused | T0 and T2 complete 12/12; `I0` stopped at 3/12 | T0 55.67; T2 40.33; incomplete `I0` is 64.00 on 3 families |
| Qwen3.6-27B | No saved result | — |

<details>
<summary>Binary-feedback results by seed and generation</summary>

Seed 1 retains generations 1 through 3. Seeds 2 and 3 are evaluated at generation 3 only. Every difference uses the same binary-feedback `I0` (60.60).

| Method | All | ID | OOD | Public | vs. I0 | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TextSelf` g1, seed 1 | 61.50 | 61.00 | 46.00 | 77.67 | +0.90 | 0.59 |
| `TextSelf` g2, seed 1 | 61.00 | 60.50 | 45.33 | 77.33 | +0.40 | 0.85 |
| `TextSelf` g3, seed 1 | 60.00 | 56.75 | 52.33 | 72.00 | −0.60 | 0.73 |
| `TextSelf` g3, seed 2 | 63.00 | 65.50 | 46.00 | 76.67 | +2.40 | 0.084 |
| `TextSelf` g3, seed 3 | 63.50 | 61.25 | 52.33 | 77.67 | +2.90 | 0.060 |
| `HybridSelf` g1, seed 1 | 65.70 | 67.50 | 51.33 | 77.67 | +5.10 | 0.00080 |
| `HybridSelf` g2, seed 1 | 64.20 | 63.50 | 48.33 | 81.00 | +3.60 | 0.012 |
| `HybridSelf` g3, seed 1 | 64.90 | 65.75 | 53.00 | 75.67 | +4.30 | 0.0036 |
| `HybridSelf` g3, seed 2 | 65.50 | 65.00 | 55.00 | 76.67 | +4.90 | 0.00080 |
| `HybridSelf` g3, seed 3 | 63.80 | 63.75 | 53.67 | 74.00 | +3.20 | 0.038 |
| `DiagReg` g1, seed 1 | 64.50 | 65.50 | 49.67 | 78.00 | +3.90 | 0.013 |
| `DiagReg` g2, seed 1 | 61.00 | 58.25 | 52.00 | 73.67 | +0.40 | 0.85 |
| `DiagReg` g3, seed 1 | 62.40 | 60.25 | 48.33 | 79.33 | +1.80 | 0.30 |
| `DiagReg` g3, seed 2 | 66.30 | 63.50 | 57.33 | 79.00 | +5.70 | 0.00040 |
| `DiagReg` g3, seed 3 | 65.80 | 65.50 | 56.00 | 76.00 | +5.20 | 0.0014 |

</details>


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
