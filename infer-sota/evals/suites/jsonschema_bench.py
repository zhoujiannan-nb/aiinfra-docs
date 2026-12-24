# -*- coding: utf-8 -*-
"""精简评测 · JSONSchemaBench（EPFL DLAB，arXiv:2501.10868）：真实世界 JSON Schema 原生合规 + CoT token 传感器。

- 数据：epfl-dlab/JSONSchemaBench（MIT）test 切分，取 2 个难子集：
  Github_hard（368 行）、Github_ultra（50 行）；每行只有 `json_schema` 与 `unique_id`
  （首次使用自动缓存到 data/bench_cache/）。
  （kubernetes / snowplow / 小号 github_hard 对推理模型实测 100% 通过，无区分度，2026-12-24 精简时去掉。）
- 题面：把 schema 原文贴进 prompt，要求模型「只输出一个符合该 schema 的 JSON 值」；
  **不使用 response_format / 约束解码**（测的是模型自身的 schema 合规能力，而不是引擎）。
- 打分：checks.extract_json 抽 JSON → jsonschema 按 `$schema` 选择对应 draft 的 validator 严格校验
  （draft-04/06/07/2019-09/2020-12 都支持）；通过 = 可解析 + 零校验错误；部分分 = 可解析 0.2 + 合规 0.8。
- 默认 20 题（github_ultra 10 / 大号 github_hard 10）：全部端通过率都饱和（100%），它的作用是
  **CoT token 传感器**（题目确定、输出短、延迟低，量化模型在此处 CoT token 膨胀最明显：实测 IQ1_M/API +79%）。
  旧版 11 题（ultra 6 + hard 5）原样保留为子集（第一轮抽样序列不变），历史 run 可按 case_key 继续配对。
  为控制单题 token，按 schema 字符数过滤候选池：ultra ≤ 60,000 字符（池 17 条，中位 58k），
  github_hard 取 [8,000, 16,000] 字符（大号 schema，池 100+ 条）；
  **候选池排除空对象 `{}` 即可合规的 schema**（真实世界很多 schema 没有 required 字段，
  模型只输出 `{}` 就能过，区分度为零），并且只保留顶层类型为 object/array 的 schema
  （评分器用 checks.extract_json 抽取 JSON 对象/数组，标量或纯 $ref schema 不入池）。
"""
import json
import random

from .. import bench_data, checks

SEED_MULT = 0x4A53424E  # "JSBN"
DEFAULT_CATS = {
    "github_ultra": 10,
    "github_hard": 10,
}   # 扩到 20 题（token 传感器：旧版 11 题原样保留为子集，历史 run 可按 case_key 继续配对）
BASE_CATS = {
    "github_ultra": 6,
    "github_hard": 5,
}   # 旧版 11 题的抽样序列（原样保留）
CAT_ORDER = ["github_hard", "github_ultra"]
PARQUET_NAME = {
    "github_hard": "Github_hard",
    "github_ultra": "Github_ultra",
}
DEFAULT_MAX_SCHEMA_CHARS = {
    "github_hard": 16000,
    "github_ultra": 60000,
}
DEFAULT_MIN_SCHEMA_CHARS = {
    "github_hard": 8000,     # 只取大号 hard schema（小号/中等实测 100% 过）
}
MAX_TOKENS = 4096   # upstream 超难 schema 输出较长，留足预算（2048 时 github_ultra 被截断）

PROMPT_TPL = (
    "Generate a JSON value that conforms to the following JSON Schema. "
    "Output only the JSON value, with no explanation and no markdown code fences.\n\n"
    "JSON Schema:\n{schema}"
)


def default_cases(seed=0):
    return sum(DEFAULT_CATS.values())


def _rel(cat):
    return "jsonschema_bench/%s/test-00000-of-00001.parquet" % PARQUET_NAME[cat]


def _validator_for(schema):
    from jsonschema.validators import validator_for
    return validator_for(schema)


def _pool(cat, max_chars, log=None, min_chars=0):
    import pyarrow.parquet as pq
    path = bench_data.ensure(_rel(cat), log=log or (lambda *_a: None))
    table = pq.read_table(path)
    d = table.to_pydict()
    out = []
    for raw, uid in zip(d.get("json_schema") or [], d.get("unique_id") or []):
        raw = raw or ""
        if max_chars and len(raw) > int(max_chars):
            continue
        if min_chars and len(raw) < int(min_chars):
            continue
        try:
            schema = json.loads(raw)
        except Exception:
            continue
        if not isinstance(schema, (dict, bool)):
            continue
        t = schema.get("type") if isinstance(schema, dict) else None
        tl = t if isinstance(t, list) else [t]
        if not any(x in ("object", "array") for x in tl):
            continue  # 只收顶层为对象/数组的 schema（评分器从回复中抽取 JSON 对象/数组；标量/无类型/纯 $ref 不入池）
        try:
            v = _validator_for(schema)(schema)
            v.check_schema(schema)
        except Exception:
            continue  # schema 自身不合法 → 不入池
        try:
            if not any(True for _ in v.iter_errors({})):
                continue  # `{}` 就能合规 → 无区分度，不入池
        except Exception:
            continue  # 校验器自身无法评估（如不可解析的 $ref）→ 不入池
        out.append((str(uid), raw, schema))
    out.sort(key=lambda x: x[0])
    return out


def _make_case(uid, raw, schema, cat):
    return {
        "case_key": "jsb:%s:%s" % (cat, uid),
        "suite": "jsonschema_bench",
        "kind": cat,
        "messages": [{"role": "user", "content": PROMPT_TPL.format(schema=raw)}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"unique_id": uid, "subset": cat, "schema": schema, "schema_chars": len(raw)},
        "meta": {"unique_id": uid, "subset": cat, "schema_chars": len(raw),
                 "draft": schema.get("$schema") if isinstance(schema, dict) else None,
                 "top_keys": sorted(schema.keys())[:12] if isinstance(schema, dict) else []},
    }


def build_cases(seed=0, limit=None, cats=None, max_schema_chars=None, min_schema_chars=None, **opts):
    seed = int(seed)
    counts = dict(cats) if cats else dict(DEFAULT_CATS)
    msc = dict(DEFAULT_MAX_SCHEMA_CHARS)
    if isinstance(max_schema_chars, dict):
        msc.update(max_schema_chars)
    msc_min = dict(DEFAULT_MIN_SCHEMA_CHARS)
    if isinstance(min_schema_chars, dict):
        msc_min.update(min_schema_chars)
    order = [c for c in CAT_ORDER if c in counts] + [c for c in counts if c not in CAT_ORDER]
    pools = {}
    for cat in order:
        k = int(counts.get(cat) or 0)
        if k <= 0 or cat not in PARQUET_NAME:
            continue
        pools[cat] = _pool(cat, msc.get(cat, 16000), min_chars=msc_min.get(cat, 0))
    # 第一轮：旧版抽样序列（rng 种子与旧版一致；要求题量不超过旧版时与原行为完全相同）
    rng1 = random.Random(seed * SEED_MULT + 29)
    picked = {}
    for cat, pool in pools.items():
        k = int(counts.get(cat) or 0)
        base_k = min(int(BASE_CATS.get(cat, 0)), k)
        pick = rng1.sample(pool, min(base_k, len(pool))) if (pool and base_k > 0) else []
        picked[cat] = list(pick)
    # 第二轮：从剩余池补足到目标题量（独立 rng，避免改变第一轮旧题的抽样序列）
    rng2 = random.Random(seed * SEED_MULT + 29 + 1)
    for cat, pool in pools.items():
        k = int(counts.get(cat) or 0)
        need = k - len(picked[cat])
        if need > 0:
            have = set(x[0] for x in picked[cat])
            rest = [x for x in pool if x[0] not in have]
            picked[cat].extend(rng2.sample(rest, min(need, len(rest))))
    cases = []
    for cat in pools:
        pick = sorted(picked[cat], key=lambda x: x[0])
        for uid, raw, schema in pick:
            cases.append(_make_case(uid, raw, schema, cat))
    if limit:
        cases = cases[:int(limit)]
    return cases


def _validate(instance, schema):
    """按 schema 的 $schema 选 validator；返回 (ok, errors, exc)。"""
    try:
        v = _validator_for(schema)(schema)
        errs = []
        for e in sorted(v.iter_errors(instance), key=lambda x: list(x.absolute_path)):
            path = "/".join(str(p) for p in e.absolute_path) or "$"
            errs.append("%s: %s" % (path, e.message))
        return (len(errs) == 0), errs[:5], None
    except Exception as e:  # 远程 $ref / 校验器自身异常
        return False, [], e


def score(case, output):
    chk = case["check"]
    if not output.get("ok"):
        err = output.get("error") or "request failed"
        return {
            "pass": False, "score": 0.0, "status": "error",
            "checks": [{"name": "request", "pass": False, "detail": err}],
            "detail": "请求失败: %s" % err,
        }
    text = output.get("content") or ""
    obj, perr = checks.extract_json(text)
    parse_ok = perr is None
    out_checks = [{"name": "json_parse", "pass": parse_ok, "detail": "ok" if parse_ok else perr}]
    schema_ok = False
    exc = None
    if parse_ok:
        schema_ok, errs, exc = _validate(obj, chk["schema"])
        out_checks.append({"name": "schema_valid", "pass": schema_ok,
                           "detail": "ok" if schema_ok else ("; ".join(errs[:4]) or repr(exc))})
    else:
        out_checks.append({"name": "schema_valid", "pass": False, "detail": "skipped (no JSON)"})
    truncated = output.get("finish_reason") == "length"
    if truncated:
        out_checks.append({"name": "not_truncated", "pass": False,
                           "detail": "finish_reason=length（输出被 max_tokens 截断）"})
    if exc is not None and not schema_ok:
        return {"pass": False, "score": 0.0, "status": "unsupported", "checks": out_checks,
                "detail": "schema 校验异常（远程 $ref 等）: %r" % (exc,)}
    passed = bool(parse_ok and schema_ok and not truncated)
    score_val = 1.0 if passed else (0.2 if parse_ok else 0.0) + (0.8 if schema_ok else 0.0)
    bad = [c for c in out_checks if not c["pass"]]
    detail = "ok" if passed else "; ".join("%s(%s)" % (c["name"], c["detail"]) for c in bad[:2])[:300]
    return {"pass": passed, "score": round(score_val, 4), "checks": out_checks,
            "detail": detail, "status": "ok"}
