# -*- coding: utf-8 -*-
"""evals —— 模型 API 评测（精简套件：4 个套件 172 题，覆盖 知识 / 数学 / 长上下文 / 结构化输出）

不依赖 agent loop：批量 OpenAI 兼容 chat/completions 调用 + 纯程序化打分。
与 collector（采集）/ benchmark（压测）/ simulator（模拟）并列，结果落 SQLite
（eval_endpoints / eval_runs / eval_cases），逐用例轨迹写 data/evals/<run_id>/。

为什么精简（2026-12-24 实测定档，5 端 t=1.0 逐题对比）：
  被砍掉的套件对「满血 vs 量化」无区分度或方向相反——
    Multi-IF：量化三档通过数反超满血 API（13–14 vs 13），token 比 −3%；
    BFCL：量化 15–17 与满血 15 混合、方向不定；
    LongBench v2：只有 1–2 题差异且全在噪声内，token 比 +6% 需约 1100 题才显著；
    Agent 多步工具：9/9 饱和，量化 token 反而少 10%；
    niah 多针召回：五端全过（8k–88k）饱和；fwe 高频词：五端几乎全截断，无区分度。
  留下的 4 个套件实测有信号，并加大题量 / 观察通过率 · CoT token · 思考截断：
    supergpqa         ← SuperGPQA 学科知识十选一（M-A-P 开源基准，按 seed 分层抽 100 题）
    aime              ← AIME 2022–2024 数学精确答案（AI-MO 验证集，固定 40 题，不随 seed 变）
    longctx_agg       ← 长上下文账本精确聚合 12 条（8k–48k token，程序化生成）
    jsonschema_bench  ← JSONSchemaBench 真实 schema 原生合规（EPFL，20 题；CoT token 传感器）

基准数据缓存到 data/bench_cache/（gitignore；首次使用自动下载，或
`python -m evals.bench_data prefetch` 一次性预下载）。longctx_agg 无需外部数据。
"""

# 精简套件（全部 4 套 172 题；不传 suite / open 即此层，默认跑全套）
TIER1_SUITES = ["supergpqa", "aime", "longctx_agg", "jsonschema_bench"]
# 兼容旧接口：不再单独分第二/三层（保留空列表，避免旧调用方 import 失败）
TIER2_SUITES = []
TIER3_SUITES = []

SUITE_NAMES = TIER1_SUITES + TIER2_SUITES + TIER3_SUITES

SUITE_TIER = {n: "tier1" for n in SUITE_NAMES}

# 评测分层（CLI --suite / Web 层选择器共用；spec 可直接传给 resolve_suites）
TIER_META = [
    {"tier": "tier1", "spec": "open", "label": "精简评测 · 4 套件",
     "desc": "SuperGPQA 100 + AIME 40 + 长上下文聚合 12 + JSONSchema 20",
     "suites": list(TIER1_SUITES)},
]

SUITE_LABELS = {
    "supergpqa": "SuperGPQA 学科知识十选一（M-A-P 开源基准，100 题）",
    "aime": "AIME 数学精确答案（AI-MO 2022–2024，固定 40 题）",
    "longctx_agg": "长上下文账本聚合 12 条（8k–48k token，程序化生成）",
    "jsonschema_bench": "JSONSchemaBench 真实 schema 原生合规（EPFL，20 题）",
}

# Web 页面「测试类型」卡片用：短名 + 一句话说明（全部走默认参数）
SUITE_SHORT = {
    "supergpqa": "SuperGPQA 十选一 100 题",
    "aime": "AIME 数学 40 题",
    "longctx_agg": "长上下文聚合 12 题",
    "jsonschema_bench": "JSONSchemaBench 20 题",
}

# 说明：考什么能力 + 怎么判分；每条 ≤50 字（Web 卡片展示）
SUITE_DESCS = {
    "supergpqa": "考学科知识：SuperGPQA 分层抽 100 题（十选一），看 CoT 与截断",
    "aime": "考数学推理：AIME 2022–2024 固定 40 题整数答案精确匹配，看 CoT",
    "longctx_agg": "考长上下文精确聚合：8k–48k token 账本求指定账号交易总额到分，截断判失败",
    "jsonschema_bench": "考结构化输出：按真实 JSON Schema 生成 JSON 严格校验，看 CoT",
}

# 卡片右上角标签
SUITE_TAGS = {
    "supergpqa": "开源基准",
    "aime": "开源题目 · 固定",
    "longctx_agg": "程序化合成",
    "jsonschema_bench": "开源基准",
}

DEFAULT_TEMPERATURE = 1.0   # 与官方 API 默认采样一致（旧默认 0.0 会让通过率偏低且口径不一致）
DEFAULT_MAX_TOKENS = {
    "supergpqa": 16384,        # 学科题推理 + 10 个选项，8192 实测 40 题中 5 题 reasoning 截断
    "aime": 24576,             # 数学推理链较长（AIME 需逐步演算），16384 实测仍偶有截断
    "longctx_agg": 24576,      # 最长 48k 档 prompt ≈ 86k token + 24576 ≈ 111k < 本地 131072 上下文
    "jsonschema_bench": 4096,  # 超难 schema 输出较长，2048 实测 github_ultra 被截断
}

__all__ = ["TIER1_SUITES", "TIER2_SUITES", "TIER3_SUITES", "SUITE_NAMES", "SUITE_TIER",
           "TIER_META", "SUITE_LABELS", "SUITE_SHORT", "SUITE_DESCS", "SUITE_TAGS",
           "DEFAULT_TEMPERATURE", "DEFAULT_MAX_TOKENS"]
