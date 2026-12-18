<div align="center">

# 🏥 Dify Medical Triage & Hospital Guide Chatflow

**高并发低延迟 · 多轮状态机 · 跨院区 RAG 导航 · 中英文实时对齐的医疗智能导诊对话流**

[![Dify](https://img.shields.io/badge/Platform-Dify%20Chatflow%20v0.5-blue?style=flat-square&logo=openai)](https://dify.ai/)
[![Model](https://img.shields.io/badge/LLM-Qwen3.8--27B%20%2F%20Qwen3--Omni--30B-6f42c1?style=flat-square)](https://github.com/QwenLM)
[![RAG](https://img.shields.io/badge/RAG-BGE--M3%20%2B%20Reranker--v2--M3-success?style=flat-square)](#)
[![Latency](https://img.shields.io/badge/Latency-5.86s%20%E2%86%92%203.17s%20(-45.9%25)-brightgreen?style=flat-square)](#二量化性能对比与实测效果)
[![Token](https://img.shields.io/badge/Preprocess%20Tokens-%E2%86%9375.3%25-orange?style=flat-square)](#二量化性能对比与实测效果)

[架构总览](#-一系统架构与工作流拓扑) · [核心优化](#-二核心优化策略与工程实现) · [性能对比](#-三量化性能对比与实测效果) · [快速部署](#-四快速导入与部署指南)

</div>

---

## 📖 项目简介

本项目是一套基于 **Dify Advanced Chatflow** 构建的企业级医院智能导诊与多轮医疗问诊助手（44 节点、50 条拓扑连线），面向真实医院多院区、多科室、多语种患者服务场景。

针对传统 Dify 对话流普遍存在的 **原生分类器黑盒延迟高（6~12s）、多轮话题状态死锁、省略句 RAG 检索失效、同科子科室漏召回、中英文切换惯性偏移** 等痛点，本项目完成了系统性的架构重构与 Prompt 工程深度调优：

- 🚀 **预处理算力骤降 75.3%**：`2,526 → 625 tokens`
- ⚡ **端到端响应提速 1.85~3.85 倍**：科室导航由 `5.86s`（高负载 `12.23s`）压降至 **`3.17s`**
- 🎯 **零遗漏精准召回**：同科室多位置（门诊、病区、儿童专科）**100% 完整命中输出**
- 🌐 **全链路动态交互**：解除话题锁死，支持 3 轮分支问诊自动收敛与**当前轮次中英文实时切换**

---

## 🗺️ 一、系统架构与工作流拓扑

### 1. 44 节点扁平化六路并行路由

<div align="center">
  <img src="assets/workflow_overview.jpg" alt="44节点Dify聊天流全景图" width="95%" />
  <br/>
  <sub>▲ 最新版 44 节点扁平化 Dify 聊天流全景拓扑（<code>0</code> 原生 Question Classifier，全链路极简直连）</sub>
</div>

### 2. 核心执行链路（Mermaid 拓扑）

```mermaid
flowchart LR
    Start([开始 sys.query]) --> FileCheck{条件分支<br/>含图片附件?}
    FileCheck -- 是 --> Omni[Qwen3-Omni-30B<br/>多模态识图问答]
    FileCheck -- 否 --> Intent[意图分类 LLM<br/>T=0.1 · max_tokens=10<br/>输出单数字 1~6]

    Intent --> Router{六路意图分流}
    Router -- "1: 科室导航" --> Extract[院区与科室二合一提取 LLM<br/>输出: 院区|科室]
    Extract --> Split[Python 代码拆分<br/>zone & dept]
    Split --> ZoneBranch{四路院区分流}
    ZoneBranch -- 未提及 --> AskZone[追问具体院区]
    ZoneBranch -- 汉口/光谷/中法 --> RAG3[三院区独立知识库<br/>BGE-M3 + Reranker]
    RAG3 --> NavLLM[LLM 院内导航<br/>子科室全量无遗漏输出]

    Router -- "2: 医院财务/QA" --> RAGQA[医院规章/常见QA检索] --> QALLM[QA 问答 LLM]
    Router -- "3: 病情咨询" --> RoundCheck{问诊轮次<br/>round ≥ 3?}
    RoundCheck -- 否 --> FollowUp[追问 LLM 10<br/>1~2关键细节 · 累加history]
    RoundCheck -- 是 --> Diagnose[诊断专家 LLM 4<br/>科室推荐 · 重置round=0]
    Router -- "4: 药品问题" --> DrugLLM[药品用法与禁忌 LLM]
    Router -- "5: 通用问答" --> GenLLM[亲切问候与日常闲聊 LLM]
    Router -- "6: 天气查询" --> CityCode[Python 城市编码解析] --> Amap[高德天气 REST API] --> WeatherLLM[天气播报+健康关怀 LLM]
```

---

## 🛠️ 二、核心优化策略与工程实现

### 1. 去黑盒极简分类：替代 Dify 原生 `Question Classifier`
- **痛点剖析**：Dify 原生问题分类器会在底层硬编码注入冗长的英文任务框架与 Few-Shot 示例，并强制模型生成包含 `keywords`、`category_id`、`category_name` 的完整 JSON。单节点输入高达 **1,200+ tokens**，生成端需逐 Token 输出 **20~40 tokens**，负载波动时单节点耗时飙升至 `4.89s`。
- **工程改造**：在画布中使用 **普通 LLM 节点 + 条件分支（`contains` 匹配）** 全面替代原生分类器；关闭 `enable_thinking`，将 `Temperature` 锁定为 `0.1`、`max_tokens=10`，强制仅输出单个数字 `1~6`，输入压缩至 **`333 tokens`（↓72.8%）**，耗时稳态压至 **`0.57s`**。

### 2. 院区识别与科室提取“二合一”融合 + 轻量分隔符解析
- **痛点剖析**：原链路串行执行【问题分类器-院区】（`1,017 tokens · 1.95s~3.49s`）与【提取查询科室】（`283 tokens · 0.52s~1.70s`），信息割裂且延迟叠加。
- **工程改造**：合并为单个带滑动窗口 Memory 的【院区与科室提取】LLM（`292 tokens · 0.68s`），采用极轻量分隔符 `院区|科室` 输出，再由 Python 代码节点（`49ms`）拆分为 `zone` 与 `dept` 两个独立变量直连三院区 RAG 检索，预处理两步合并提速 **3.40 倍**。

### 3. 解除状态死锁 & 分支式医疗问诊状态机
- **解除 `dz` 锁死**：彻底删除原版将对话死锁在问诊分支的持久化变量 `dz`，依托 Memory 窗口与最新轮次语义优先规则，实现问诊中途随时自由切换查导航、问药品或查天气。
- **三轮分支状态机**：基于 `round` 计数器分离 `round < 3`（亲切口语化追问 `LLM 10` 并累加 `history`）与 `round >= 3`（基于完整 `history` 给出初步分析、对应就诊科室推荐及 80 字以内护理建议，并自动清零重置），去除机械生硬的免责声明套话与 Markdown/括号备注。

### 4. 多轮指代消解、RAG 零漏项与跨语言实时对齐
- **指代与省略句提取**：精准还原“那汉口院区呢？”、“这个科室在几楼？”对应的目标科室，解决短句直接检索知识库召回失败问题。
- **同科子科室 100% 召回**：针对检索命中多位置（如 `神经内科`、`神经内科病区`、`儿童神经内科`）却在生成端被主观过滤的问题，通过强约束提示词确保所有关联门诊、病区及儿童专科零遗漏展示。
- **中英文实时跟随对齐**：排查并清除 `LLM 10` 的 `Memory` 查询模板中残留的中文示例干扰，在全链路所有用户交互节点置顶最高优先级语言规则——**严格以当前最新一轮输入语言为准（忽略历史语言惯性）**，确保中文问诊中途插入英文短句（如 `"two months"`）时立即切换为全英文回复。

---

## 📊 三、量化性能对比与实测效果

### 1. 优化前后核心指标对比表

以高频核心测试句 **“神经内科在光谷院区的哪些位置”** 及 **“我最近老是头痛，已经两天了”** 为基准实测：

| 优化维度 | 改造前（双原生分类器版） | 改造后（本仓库终版） | 实测提升与收益 |
| :--- | :--- | :--- | :--- |
| **意图识别节点** | `1,226 tokens · 1.32s ~ 4.89s` | `333 tokens · 0.57s ~ 1.32s` | **算力 ↓72.8% · 最高提速 4.0 倍** |
| **院区 + 科室提取** | `1,300 tokens · 2.47s ~ 5.19s` | `292 tokens · 0.73s` | **算力 ↓77.5% · 提速 3.40 倍** |
| **预处理总算力** | `2,526 tokens` | **`625 tokens`** | **总算力开销降低 75.3%** |
| **科室导航端到端** | `5.86s`（高负载峰值 `12.23s`） | **`3.17s`** | **总耗时 ↓45.9%（提速 1.85~3.85 倍）** |
| **病情咨询首轮** | `1,296 tokens · 4.16s` | `401 tokens · 3.20s` | **算力 ↓69.1% · 提速 1.30 倍** |
| **RAG 召回与交互** | 漏儿童专科 / `dz` 死锁 / 语言惯性 | 子科室全量输出 / 自由跳转 / 实时双语 | **100% 完整召回与多轮体验闭环** |

### 2. 实测运行日志对比截图

<table>
  <tr>
    <th width="50%">🔴 改造前：双原生分类器版（5.86s · 2,526 tokens）</th>
    <th width="50%">🟢 改造后：极简 LLM + 二合一版（3.17s · 625 tokens）</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/nav_before_5.86s.jpg" alt="改造前导航日志" width="95%" /></td>
    <td align="center"><img src="assets/nav_after_3.17s.jpg" alt="改造后导航日志" width="95%" /></td>
  </tr>
  <tr>
    <th width="50%">🔴 高负载下：原生分类器抖动（4.894s · 1,226 tok）</th>
    <th width="50%">🟢 替换后：极简 LLM 稳定响应（1.153s · 333 tok）</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/classifier_before_4.89s.jpg" alt="原生分类器高负载" width="95%" /></td>
    <td align="center"><img src="assets/classifier_after_1.15s.jpg" alt="极简LLM替换后" width="95%" /></td>
  </tr>
</table>

<details>
<summary>📌 点击展开：病情咨询分支实测截图（1.316s 分类 + 亲切口语化追问）</summary>
<div align="center">
  <br/>
  <img src="assets/consultation_1.31s.jpg" alt="病情咨询追问实测" width="55%" />
</div>
</details>

---

## 📂 四、仓库结构

```text
Dify-Medical-chatflow/
├── README.md                              # 项目说明、架构设计及量化评测文档
├── .gitignore
├── assets/                                # Dify 全景拓扑图与各阶段性能对比实测截图
│   ├── workflow_overview.jpg
│   ├── nav_before_5.86s.jpg
│   ├── nav_after_3.17s.jpg
│   ├── classifier_before_4.89s.jpg
│   ├── classifier_after_1.15s.jpg
│   └── consultation_1.31s.jpg
└── workflows/
    └── medical_triage_chatflow.yml        # Dify DSL 导出文件（已脱敏，可直接导入）
```

---

## 🚀 五、快速导入与部署指南

1. **导入 DSL**：登录 Dify 控制台 $\rightarrow$ **工作室** $\rightarrow$ **导入 DSL 文件** $\rightarrow$ 选择本仓库的 [`workflows/medical_triage_chatflow.yml`](workflows/medical_triage_chatflow.yml)。
2. **模型配置**：在 Dify 模型供应商中确保已接入以下模型（或替换为你的等效模型）：
   - 主力对话与分类路由：`qwen3.8-27b`（`vLLM` / OpenAI 兼容接口）
   - 多模态识图分支：`Qwen3-Omni-30B-A3B-Instruct`
   - 知识库向量与重排：`bge-m3` + `bge-reranker-v2-m3`
3. **绑定知识库**：为工作流中的 5 个知识检索节点（汉口、光谷、中法三院区科室分布 + 医院基础/财务 + 常见 QA）关联你本地 Dify 的对应知识库。
4. **配置天气 API Key（可选）**：本仓库 YAML 已对密钥做安全脱敏处理；如需启用天气查询分支，请在 `获取高德天气预报` HTTP 请求节点中，将 URL 里的 `YOUR_AMAP_API_KEY` 替换为你自己申请的高德开放平台 Web 服务 Key。

---

## 🔒 六、隐私脱敏与免责声明（Privacy & Disclaimer）

- **数据与配置脱敏**：本仓库仅作为 Dify 工作流编排架构、Prompt 工程调优及性能评测的技术交流展示。仓库内的 DSL 导出文件已全面移除或脱敏处理了第三方 API 密钥、内部服务器模型路径及私有环境配置；工作流中的知识库节点仅保留 Dify 导出的抽象加密 ID 占位符，**不包含任何实际业务知识库原文件、院内敏感数据或真实患者隐私记录**。
- **医疗免责声明**：本项目中涉及的智能问诊、科室推荐与健康建议仅用于大模型对话流技术验证与效果演示，不构成任何临床医疗诊断、用药指导或专业医疗建议。如有身体不适，请前往正规医疗机构就诊。

---

<div align="center">
  <sub>Created & Optimized by <b>Jensen-Yang-CN</b> · 2026</sub>
</div>
