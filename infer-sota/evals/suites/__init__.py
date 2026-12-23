# -*- coding: utf-8 -*-
"""评测套件注册表：名字 → 模块（build_cases / score），按两层组织。

第一层 · 公开基准（`open` / `tier1`，默认，55 题；固定公开数据、官方评分规则）：
  multi_if / longbench_v2 / bfcl / jsonschema_bench
第二层（`tier2`，90 题）：
  aime（固定 40 题）/ supergpqa（seed 抽样 40 题）/ longctx_synth（程序化合成 10 条）
`all` = 全部 7 套 145 题。数据缓存于 data/bench_cache/（longctx_synth 无外部数据）。
"""
from .. import TIER1_SUITES, TIER2_SUITES
from . import aime, bfcl, jsonschema_bench, longbench_v2, longctx_synth, multi_if, supergpqa

MODULES = {
    "multi_if": multi_if,
    "longbench_v2": longbench_v2,
    "bfcl": bfcl,
    "jsonschema_bench": jsonschema_bench,
    "aime": aime,
    "supergpqa": supergpqa,
    "longctx_synth": longctx_synth,
}

ALL_SUITES = list(MODULES.keys())

# 分组名 → 套件列表（按层整体选择；也可与套件名混写在逗号列表里）
SUITE_GROUPS = {
    "open": TIER1_SUITES,
    "tier1": TIER1_SUITES,
    "layer1": TIER1_SUITES,
    "tier2": TIER2_SUITES,
    "layer2": TIER2_SUITES,
    "all": ALL_SUITES,
}

# 默认（不传 suite / 空列表）= 第一层 4 个公开基准 55 题，保持原默认与指纹不变
DEFAULT_SUITES = TIER1_SUITES

# 各套件 build_cases 可接受的选项（来自 CLI/Web 的 options dict）
SUITE_OPTIONS = {
    "multi_if": ("per_lang", "hard"),
    "longbench_v2": ("length", "max_context_chars"),
    "bfcl": ("cats",),
    "jsonschema_bench": ("cats", "max_schema_chars", "min_schema_chars"),
    "aime": (),
    "supergpqa": (),
    "longctx_synth": (),
}


def resolve_suites(spec=None):
    """把 None / 'open|tier1' / 'tier2' / 'all' / 'a,b,c' / list 解析成合法套件名列表。

    - 默认（None / '' / []）= 第一层 `open`：4 个公开基准 55 题（与原行为一致）；
    - 'tier2'（别名 'layer2'）= 第二层：aime + supergpqa + longctx_synth（90 题）；
    - 'all' = 全部 7 套 145 题；也可直接写套件名，或分组名与套件名混写（按出现顺序去重）。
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
                "未知套件: %s（可选: all / open / tier2 / %s）" % (t, ", ".join(ALL_SUITES)))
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
