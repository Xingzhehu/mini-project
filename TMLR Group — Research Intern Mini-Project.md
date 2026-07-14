# TMLR Group — Research Intern Mini-Project

**Confidential — For Intern Screening Only**

# 复现 TCOD 并集成到 AlphaApollo：多轮自主代理的时序课程 On-Policy Distillation

| 项目              | 内容                                                                                                                                                                                         |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Framework**   | AlphaApollo (https://github.com/tmlr-group/AlphaApollo) + TCOD (Temporal Curriculum On-Policy Distillation)                                                                                |
| **Environment** | 多轮交互式代理环境（ALFWorld、WebShop、ScienceWorld 等）。支持部分可观测、长 horizon（最多 15–30 turns）的 tool-use / ReAct 式任务。                                                                                        |
| **Model**       | 推荐使用论文中评测过的 teacher-student 组合（例如 Qwen2.5 / Llama3 系列不同规模配对）。**全程使用同一对 teacher-student 模型**。访问方式自定（vLLM/sglang）。                                                                           |
| **Tasks**       | Task A: 复现 TCOD 基线（ALFWorld / WebShop 子集）<br>Task B: 将 TCOD 时序课程机制集成到 AlphaApollo 的多轮蒸馏 / 训练流程<br>Task C: GitHub 提交记录与文档<br>Bonus: 两种课程变体（F2B / B2F）对比 + 在 AlphaApollo 现有 benchmark 上的扩展实验 |
| **建议完成时间**      | 一周～两周                                                                                                                                                                                      |
| **难度**          | ★★★★☆（中等偏难；本题聚焦多轮代理蒸馏的稳定训练，是当前 agentic learning 的重要方向）                                                                                                                                     |

## ⚠ 重要提示

1. **关于 Vibe Coding**：可以使用 AI 辅助编程，但面试会重点追问**核心实现**（Trajectory-Level KL Instability 的成因、时序课程调度逻辑、F2B 与 B2F 的区别、与 AlphaApollo 现有训练流程的集成方式等）。请确保理解每一处关键修改。

2. **该改哪里（重要）**：`rollout` 主循环基本保持不变。真正的扩展点在于：
   - `workflows/` 下的 SFT / 蒸馏相关训练脚本（或自定义 distillation loop）
   - 轨迹收集与课程调度模块（控制每个 training step 暴露给 student 的 trajectory depth `k`）
   - 损失计算部分（支持 truncated trajectory 的 KL 目标）
   
   请先熟悉 AlphaApollo 当前的多轮轨迹收集、经验回放以及 distillation 实现，再动手修改。

3. **模型选择**：建议使用论文中已验证的 teacher-student 规模组合，便于与原论文结果对齐。不同量化方式或 decoding 参数可能带来轻微差异，属于可接受范围。

4. **算力与安装**：需要多卡 GPU（蒸馏训练）。按 AlphaApollo 官方安装流程进行。TCOD 原仓库代码可作为参考，但核心逻辑需在 AlphaApollo 框架内实现。

5. **背景要求**：对多轮代理（ReAct-style）、On-Policy Distillation 有基本理解即可。不需要从零实现环境，重点在于课程机制的集成与稳定性分析。

---

## 1. 背景介绍

### 1.1 AlphaApollo 的多轮代理学习能力

AlphaApollo 支持多轮交互式推理与学习，具备工具调用、轨迹收集、SFT 以及基于 verl 的 RL 能力。目前在数学工具链和部分交互任务上已有较好支持。本题希望将其扩展到更具挑战性的**多轮自主代理蒸馏**场景。

### 1.2 TCOD：解决多轮 On-Policy Distillation 的核心问题

**问题定义**：在多轮代理任务中，直接使用 On-Policy Distillation（OPD）会遇到 **Trajectory-Level KL Instability**：
- 随着训练进行，KL 散度持续上升，同时成功率下降
- 即使收敛后 KL 仍居高不下
- 根本原因是 **inter-turn error compounding**：早期错误会累积，导致后续状态偏离 teacher 的有效支持区域，使蒸馏信号失效

**TCOD 解决方案**（Temporal Curriculum On-Policy Distillation）：

核心思想是**控制学生在训练早期接触的轨迹深度（trajectory depth）**，采用课程学习（Curriculum）方式从短到长逐步增加。

论文提出两种变体：

- **TCOD-F2B (Forward-to-Backward)**：学生从轨迹开头逐步 rollout 更长的前缀（k 从小到大增长）。目标是让学生先掌握早期决策，再逐步学习长程规划。
- **TCOD-B2F (Backward-to-Forward)**：教师先执行成功轨迹的 prefix（stop-gradient），学生只负责后续 k 步。随着训练进行逐步减少教师 prefix，让学生从“容易接管”的后半段开始学习，再向前扩展。

两种方法都通过线性 pacing 控制课程进度：

```
k = k_start + floor(n / η)
```

其中 `n` 为训练步数，`η` 为课程增长率超参。

实验表明，TCOD 能显著缓解 KL 不稳定问题，在 ALFWorld、WebShop、ScienceWorld 上相对 vanilla OPD 提升最高 **18 个点**，甚至能在部分 teacher 失败的 hard task 上超越 teacher。

---

## 2. 任务描述

### Task A: 复现 TCOD 基线 (30 分)

**目标**：跑通 TCOD，在至少一个 benchmark（推荐 ALFWorld 或 WebShop）上复现论文主要结果。

**要求**：
- 搭建 TCOD 实验环境，复现论文中的 teacher-student 蒸馏设置。
- 在 ALFWorld / WebShop（或 ScienceWorld）上运行 vanilla OPD 与 TCOD 对比实验。
- 报告关键指标：success rate、KL divergence 曲线、训练稳定性、收敛速度。
- 与论文结果进行对齐分析（允许因模型规模、解码参数等带来的合理差异，并给出归因）。

### Task B: 集成到 AlphaApollo（核心任务，50 分）

**目标**：将 TCOD 的时序课程机制集成到 AlphaApollo 的多轮代理训练/蒸馏流程中。

**要求**：
- 在 AlphaApollo 的轨迹收集或训练循环中实现 **temporal curriculum** 调度（支持动态控制每个 step 的 trajectory depth `k`）。
- 实现至少一种课程变体（优先 F2B，或同时实现 F2B 与 B2F）。
- 修改损失计算，支持对 truncated trajectory 进行 KL 蒸馏。
- 保持与现有 rollout、经验回放、SFT/RL 流程的兼容性。
- 在 AlphaApollo 支持的 benchmark（或新增 ALFWorld/WebShop 环境）上进行实验，对比 vanilla distillation 与集成 TCOD 后的稳定性与性能。
- 提供清晰的消融实验（不同课程增长率 η、k_start 的影响）。

**验收标准**：TCOD 集成后应能观察到 KL 更稳定、成功率提升或训练更快收敛。若存在差距，需给出合理分析（课程调度时机、truncated trajectory 处理、prompt 格式差异等）。

### Task C: GitHub 提交记录与文档 (20 分)

**要求**：
- 多次有意义 commit，commit message 清晰规范。
- `README.md` 包含：
  - 核心改动说明（课程调度实现位置、F2B/B2F 逻辑）
  - 复现命令（一条命令跑 Task A，一条命令跑 Task B）
  - 结果对比表（vanilla OPD vs TCOD）
  - 遇到的问题与解决方案
- 保存关键实验轨迹与训练曲线（KL 曲线、success rate 变化等）。

### Bonus: 深入对比与扩展 (+30 分)

- 同时实现并对比 **TCOD-F2B** 和 **TCOD-B2F** 两种变体在同一 benchmark 上的表现。
- 分析课程机制对不同难度任务（seen / unseen / hard）的泛化影响。
- 探索将 TCOD 与 AlphaApollo 现有的 RL 方法（如 GRPO）的可能性。

---

## 3. 提交物

- GitHub 仓库（代码 + 配置 + README + commit 历史）
- 实验日志与结果汇总（包含 KL 曲线、success rate、训练效率对比）
- 关键 case 的轨迹记录与可视化

## 4. 自查参考

1. Task A 结果与 TCOD 论文趋势一致（KL 稳定性改善、性能提升）。
2. Task B 集成后，训练过程中 KL 发散问题得到缓解，成功率或收敛速度优于 baseline。
3. 若大量训练不稳定或 KL 持续上升，优先检查课程调度逻辑、truncated trajectory 的处理以及 on-policy 约束是否被破坏。
4. Bonus 部分应能清晰展示两种课程变体的差异及适用场景。

## 5. 参考资料

- TCOD 论文: https://arxiv.org/abs/2604.24005
- TCOD GitHub（若公开）: https://github.com/kokolerk/TCOD
- AlphaApollo 仓库及多轮训练相关代码
- verl-agent 仓库及多轮训练相关代码
- ALFWorld / WebShop / ScienceWorld 官方环境文档