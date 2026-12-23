# -*- coding: utf-8 -*-
"""evals —— 模型 API 评测（两层套件：公开基准 55 题 + 第二层 90 题，共 7 个套件 145 题）

不依赖 agent loop：批量 OpenAI 兼容 chat/completions 调用 + 纯程序化打分。
与 collector（采集）/ benchmark（压测）/ simulator（模拟）并列，结果落 SQLite
（eval_endpoints / eval_runs / eval_cases），逐用例轨迹写 data/evals/<run_id>/。

第一层 · 公开基准（`open` / `tier1`，默认，共 55 题；数据与评分规则对齐官方实现）：
  multi_if          ← Multi-IF（Meta，3 轮 × 8 语言，官方 IFEval 规则）
  longbench_v2      ← LongBench v2（THUDM，真实长文四选一）
  bfcl              ← BFCL v4（Berkeley，函数调用 AST）
  jsonschema_bench  ← JSONSchemaBench（EPFL，真实 schema 原生合规）
第二层（`tier2`，共 90 题）：
  aime              ← AIME 2022–2024 数学精确答案（AI-MO 验证集，固定 40 题，不随 seed 变）
  supergpqa         ← SuperGPQA 学科知识十选一（M-A-P，按 seed 分层抽 40 题）
  longctx_synth     ← 合成长上下文 10 条（16k–64k token：4 码召回 / 高频词 top3 / 金额求和）
基准数据缓存到 data/bench_cache/（gitignore；首次使用自动下载，或
`python -m evals.bench_data prefetch` 一次性预下载）。
"""

# 第一层：4 个开源公开基准 55 题（不传 suite / open 即此层，与原指纹一致）
TIER1_SUITES = ["multi_if", "longbench_v2", "bfcl", "jsonschema_bench"]
# 第二层：AIME 40（固定）+ SuperGPQA 40（seed 抽样）+ 长上下文合成 10 = 90 题
TIER2_SUITES = ["aime", "supergpqa", "longctx_synth"]

SUITE_NAMES = TIER1_SUITES + TIER2_SUITES

SUITE_TIER = {**{n: "tier1" for n in TIER1_SUITES}, **{n: "tier2" for n in TIER2_SUITES}}

# 评测分层（CLI --suite / Web 层选择器共用；spec 可直接传给 resolve_suites）
TIER_META = [
    {"tier": "tier1", "spec": "open", "label": "第一层 · 公开基准",
     "desc": "4 个开源公开基准", "suites": list(TIER1_SUITES)},
    {"tier": "tier2", "spec": "tier2", "label": "第二层 · 数学 · 知识 · 长上下文",
     "desc": "AIME 40 + SuperGPQA 40 + 长上下文合成 10", "suites": list(TIER2_SUITES)},
    {"tier": "all", "spec": "all", "label": "全部",
     "desc": "7 个套件全跑", "suites": list(SUITE_NAMES)},
]

SUITE_LABELS = {
    "multi_if": "Multi-IF 多轮多语言指令遵循（Meta 开源基准）",
    "longbench_v2": "LongBench v2 长文理解四选一（THUDM 开源基准）",
    "bfcl": "BFCL v4 函数调用 AST（Berkeley 开源基准）",
    "jsonschema_bench": "JSONSchemaBench 真实 schema 原生合规（EPFL 开源基准）",
    "aime": "AIME 数学精确答案（AI-MO 2022–2024，固定 40 题）",
    "supergpqa": "SuperGPQA 学科知识十选一（M-A-P 开源基准）",
    "longctx_synth": "长上下文合成 10 条（程序化生成）",
}

# Web 页面「测试类型」卡片用：短名 + 一句话说明（全部走默认参数）
SUITE_SHORT = {
    "multi_if": "Multi-IF 多轮指令",
    "longbench_v2": "LongBench v2 长文",
    "bfcl": "BFCL 工具调用",
    "jsonschema_bench": "JSONSchemaBench",
    "aime": "AIME 数学 40 题",
    "supergpqa": "SuperGPQA 十选一",
    "longctx_synth": "长上下文合成",
}

# 说明：考什么能力 + 怎么判分；每条 ≤50 字（Web 卡片展示）
SUITE_DESCS = {
    "multi_if": "考多轮指令遵循：3 轮累积指令×8 种语言，官方 IFEval 逐条判 strict/loose",
    "longbench_v2": "考长上下文理解：真实长文档四选一（6 类任务），答案字母精确匹配",
    "bfcl": "考函数调用：按 OpenAI tools 协议选函数与填参，官方 AST 规则判对错",
    "jsonschema_bench": "考结构化输出合规：按真实 JSON Schema 生成 JSON，对应 draft 严格校验",
    "aime": "考数学推理与精确计算：AIME 2022–2024 固定 40 题，整数答案（0–999）精确匹配",
    "supergpqa": "考学科知识推理：SuperGPQA 按 seed 抽 40 题（10 选 1），选项字母精确匹配",
    "longctx_synth": "考长上下文检索与聚合：16k–64k token 合成文档，4 码召回/高频词/金额求和",
}

# 卡片右上角标签
SUITE_TAGS = {
    "multi_if": "开源基准",
    "longbench_v2": "开源基准",
    "bfcl": "开源基准",
    "jsonschema_bench": "开源基准",
    "aime": "开源题目 · 固定",
    "supergpqa": "开源基准",
    "longctx_synth": "程序化合成",
}

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = {
    "multi_if": 8192,
    "longbench_v2": 4096,
    "bfcl": 1024,
    "jsonschema_bench": 4096,
    "aime": 16384,        # 数学推理链较长（AIME 需逐步演算），给足 reasoning 预算
    "supergpqa": 8192,    # 学科题推理 + 10 个选项，留足 reasoning 预算
    "longctx_synth": 4096,  # 答案很短（4 个码 / 3 个标签 / 1 个整数），给推理模型留余量
}

__all__ = ["TIER1_SUITES", "TIER2_SUITES", "SUITE_NAMES", "SUITE_TIER", "TIER_META",
           "SUITE_LABELS", "SUITE_SHORT", "SUITE_DESCS", "SUITE_TAGS",
           "DEFAULT_TEMPERATURE", "DEFAULT_MAX_TOKENS"]
