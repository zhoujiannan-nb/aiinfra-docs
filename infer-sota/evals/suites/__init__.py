# -*- coding: utf-8 -*-
"""评测套件注册表：名字 → 模块（build_cases / score），精简为 4 个套件 172 题。

精简评测（默认 / `open` / `tier1` = 全部 4 套 172 题）：
  supergpqa         SuperGPQA 学科知识十选一（100 题，seed 分层抽样；观察通过率 / CoT token / 截断）
  aime              AIME 数学精确答案（固定 40 题；CoT token 传感器）
  longctx_agg       长上下文账本精确聚合（12 条：8k–48k token，程序化合成）
  jsonschema_bench  JSONSchemaBench 真实 schema 原生合规（20 题；CoT token 传感器）

数据缓存于 data/bench_cache/（longctx_agg 无外部数据）。
"""
from .. import TIER1_SUITES, TIER2_SUITES, TIER3_SUITES
from . import aime, jsonschema_bench, longctx_agg, supergpqa

MODULES = {
    "supergpqa": supergpqa,
    "aime": aime,
    "longctx_agg": longctx_agg,
    "jsonschema_bench": jsonschema_bench,
}

ALL_SUITES = list(MODULES.keys())

# 分组名 → 套件列表（按层整体选择；也可与套件名混写在逗号列表里）
SUITE_GROUPS = {
    "open": TIER1_SUITES,
    "tier1": TIER1_SUITES,
    "layer1": TIER1_SUITES,
    "all": ALL_SUITES,
}

# 默认（不传 suite / 空列表）= 全套 4 个套件 172 题
DEFAULT_SUITES = TIER1_SUITES

# 各套件 build_cases 可接受的选项（来自 CLI/Web 的 options dict）
SUITE_OPTIONS = {
    "supergpqa": (),
    "aime": (),
    "longctx_agg": (),
    "jsonschema_bench": ("cats", "max_schema_chars", "min_schema_chars"),
}


def resolve_suites(spec=None):
    """把 None / 'open|tier1' / 'all' / 'a,b,c' / list 解析成合法套件名列表。

    - 默认（None / '' / []）= 全套 4 个套件 172 题（supergpqa / aime / longctx_agg / jsonschema_bench）；
    - 'all'（别名 open / tier1 / layer1）= 同样 4 套；
    - 也可直接写套件名，或分组名与套件名混写（按出现顺序去重）。
    """
    if isinstance(spec, str):
        tokens = [s.strip() for s in spec.split(",") if s.strip()]
    elif spec is None:
        tokens = []
    else:
        tokens = [str(s).strip() for s in spec if str(s).strip()]
    if not tokens:
        return list(DEFAULT_SUITES)
    out = []
    for t in tokens:
        key = t.lower()
        if key in SUITE_GROUPS:
            seq = SUITE_GROUPS[key]
        elif t in MODULES:
            seq = [t]
        else:
            raise ValueError(
                "未知套件: %s（可选: all / open / %s）" % (t, ", ".join(ALL_SUITES)))
        for n in seq:
            if n not in out:
                out.append(n)
    return out


def build_cases(suite, seed=0, limit=None, options=None):
    mod = MODULES[suite]
    raw = (options or {}).get(suite)
    opts = dict(raw) if isinstance(raw, dict) else {}
    allowed = SUITE_OPTIONS.get(suite, ())
    opts = {k: v for k, v in opts.items() if k in allowed and v is not None}
    return mod.build_cases(seed=seed, limit=limit, **opts)


def score(suite, case, output):
    return MODULES[suite].score(case, output)
