# -*- coding: utf-8 -*-
"""横向对比看板：把多端点 / 多套件的评测结果汇总成一张表（满血 vs 量化 vs 第三方 API）。

数据来源就是 eval_runs/eval_cases 的 summary（不重新请求端点）。选取规则：
  每个（端点 × 套件）取「题量最多」的 ok 运行；题量相同取最新 runID。
  这样小规模冒烟（--limit 1/2）不会盖掉完整运行；同一套件不同 seed/指纹会在警告里标出。

指标：
  通过率      各套件 passed/cases，合计按题数加权
  tokens/通过 该端点所有计入运行的 total_tokens ÷ passed（做对一题平均花多少 token）
  截断率      finish_reason=length 占比（看 max_tokens 是否够、量化是否更容易想不完）
  推理占比    reasoning_tokens / completion_tokens（思考长度，量化常更啰嗦）
"""
import statistics

from . import SUITE_LABELS, SUITE_NAMES


def _cot_of(v, truncated=None):
    """思考长度（CoT）指标兜底：优先 summary 新字段，旧 summary 用合计值近似。"""
    v = v or {}
    cases = int(v.get("cases") or 0)
    comp = int(v.get("completion_tokens") or 0)
    reas = int(v.get("reasoning_tokens") or 0)
    share = v.get("reasoning_share")
    if share is None:
        share = (reas / float(comp)) if comp else 0.0
    r_mean = v.get("reasoning_mean")
    if r_mean is None:
        r_mean = round(reas / float(cases), 1) if cases else None
    trunc = v.get("truncated") if truncated is None else truncated
    trunc_rate = v.get("truncated_rate")
    if trunc_rate is None:
        trunc_rate = round(int(trunc or 0) / float(cases), 4) if cases else 0.0
    return {"reasoning_median": v.get("reasoning_median"),
            "reasoning_mean": r_mean,
            "reasoning_share": share,
            "truncated_rate": trunc_rate}


def _suite_summary(run, suite):
    s = run.get("summary") or {}
    return (s.get("suites") or {}).get(suite) or {}


def select_runs(store, endpoints=None, suites=None):
    """按（端点 × 套件）选题量最多的 ok 运行，返回选中的 run 列表（按端点/套件去重）。

    优先级：repeat=1 优先（repeat>1 是同一题的多次采样，不能和单次运行混比）→ 题量多
    （完整运行盖过 --limit 冒烟）→ runID 新。
    """
    want_suites = set(suites) if suites else None
    runs = store.list_eval_runs(limit=100000)
    best = {}
    best_rank = {}
    for r in runs:
        if r.get("status") != "ok":
            continue
        ep = r.get("endpoint") or ""
        if endpoints and ep not in endpoints:
            continue
        rep = int((r.get("config") or {}).get("repeat") or 1)
        for suite, ss in ((r.get("summary") or {}).get("suites") or {}).items():
            if want_suites is not None and suite not in want_suites:
                continue
            cases = int(ss.get("cases") or 0)
            if cases <= 0:
                continue
            key = (ep, suite)
            rank = (1 if rep == 1 else 0, cases, r.get("id") or "")
            if key not in best_rank or rank > best_rank[key]:
                best[key] = r
                best_rank[key] = rank
    return list({id(r): r for r in best.values()}.values())


def build_board(store, endpoints=None, suites=None):
    """汇总横向对比看板；返回结构化 dict（供 render_board / --json）。"""
    if isinstance(endpoints, str):
        endpoints = [x.strip() for x in endpoints.split(",") if x.strip()]
    if isinstance(suites, str):
        suites = [x.strip() for x in suites.split(",") if x.strip()]
    if not suites:
        suites = list(SUITE_NAMES)   # 只统计当前注册的套件（已砍掉的旧套件历史运行不混入看板）
    picked = select_runs(store, endpoints=endpoints, suites=suites)
    eps = sorted({r.get("endpoint") or "" for r in picked})
    want = [n for n in SUITE_NAMES if n in suites] + [n for n in suites if n not in SUITE_NAMES]
    suite_order = [n for n in want if any(n in (r.get("summary") or {}).get("suites", {})
                                          for r in picked)]
    suite_order += sorted({s for r in picked for s in (r.get("summary") or {}).get("suites", {})
                           if s in suites and s not in suite_order})
    rows = []
    warnings = []
    for ep in eps:
        row = {"endpoint": ep, "model": None, "suites": {}, "total": {}, "runs": {}}
        tot_cases = tot_passed = tot_tokens = tot_prompt = tot_comp = tot_reason = 0
        tot_trunc = tot_errors = tot_lat = 0.0
        tot_requests = 0
        tot_reason_list = []
        tot_cot_cases = 0
        agent_steps = agent_steps_cases = 0
        agent_tc = 0
        agent_tokens = agent_passed = 0
        for suite in suite_order:
            # 该端点上该套件被选中的运行
            cand = [r for r in picked if (r.get("endpoint") or "") == ep and suite in
                    ((r.get("summary") or {}).get("suites") or {})]
            if not cand:
                continue
            r = max(cand, key=lambda x: (int(_suite_summary(x, suite).get("cases") or 0), x.get("id") or ""))
            ss = _suite_summary(r, suite)
            cases = int(ss.get("cases") or 0)
            passed = int(ss.get("passed") or 0)
            row["model"] = row["model"] or r.get("model")
            row["runs"][suite] = r.get("id")
            cot = _cot_of(ss)
            row["suites"][suite] = {
                "cases": cases, "passed": passed,
                "pass_rate": round(passed / cases, 4) if cases else 0.0,
                "score": ss.get("score"),
                "tokens": int(ss.get("total_tokens") or 0),
                "tokens_per_pass": round(int(ss.get("total_tokens") or 0) / passed, 1) if passed else None,
                "truncated": int(ss.get("truncated") or 0),
                "truncated_rate": cot["truncated_rate"],
                "reasoning_tokens": int(ss.get("reasoning_tokens") or 0),
                "reasoning_median": cot["reasoning_median"],
                "reasoning_mean": cot["reasoning_mean"],
                "reasoning_share": cot["reasoning_share"],
                "avg_steps": ss.get("avg_steps"),
                "avg_tool_calls": ss.get("avg_tool_calls"),
                "avg_latency_s": ss.get("avg_latency_s"),
                "raw": ss,
            }
            rlist = ss.get("reasoning_per_case")
            if isinstance(rlist, list):
                tot_reason_list.extend(int(x or 0) for x in rlist)
                tot_cot_cases += len(rlist)
            elif cases:
                tot_cot_cases += cases
            tot_cases += cases
            tot_passed += passed
            tot_tokens += int(ss.get("total_tokens") or 0)
            tot_prompt += int(ss.get("prompt_tokens") or 0)
            tot_comp += int(ss.get("completion_tokens") or 0)
            tot_reason += int(ss.get("reasoning_tokens") or 0)
            tot_trunc += int(ss.get("truncated") or 0)
            tot_errors += int(ss.get("errors") or 0)
            tot_requests += int(ss.get("requests") or 0)
            tot_lat += float(ss.get("avg_latency_s") or 0.0) * cases
            if suite == "agent_tasks" and cases:
                agent_steps += float(ss.get("avg_steps") or 0.0) * cases
                agent_tc += float(ss.get("avg_tool_calls") or 0.0) * cases
                agent_steps_cases += cases
                agent_tokens += int(ss.get("total_tokens") or 0)
                agent_passed += passed
            fp = ((r.get("config") or {}).get("dataset_fingerprint")
                  if r.get("config") else None)
            row["suites"][suite]["dataset_fingerprint"] = fp
            row["suites"][suite]["seed"] = (r.get("config") or {}).get("seed")
        if not tot_cases:
            continue
        row["total"] = {
            "cases": tot_cases, "passed": tot_passed,
            "pass_rate": round(tot_passed / tot_cases, 4) if tot_cases else 0.0,
            "tokens": tot_tokens,
            "prompt_tokens": tot_prompt, "completion_tokens": tot_comp,
            "reasoning_tokens": tot_reason,
            "reasoning_share": round(tot_reason / tot_comp, 4) if tot_comp else 0.0,
            "tokens_per_pass": round(tot_tokens / tot_passed, 1) if tot_passed else None,
            "truncated": int(tot_trunc),
            "truncated_rate": round(tot_trunc / tot_cases, 4) if tot_cases else 0.0,
            "errors": int(tot_errors),
            "requests": int(tot_requests),
            "avg_latency_s": round(tot_lat / tot_cases, 2) if tot_cases else 0.0,
            "avg_completion_tokens": round(tot_comp / tot_cases, 1) if tot_cases else 0.0,
            "cot_cases": int(tot_cot_cases),
            "reasoning_median": (round(statistics.median(tot_reason_list), 1)
                                 if tot_reason_list else None),
            "reasoning_mean": (round(tot_reason / float(tot_cot_cases), 1)
                               if tot_cot_cases else None),
            "agent_cases": agent_steps_cases,
            "agent_avg_steps": round(agent_steps / agent_steps_cases, 2) if agent_steps_cases else None,
            "agent_avg_tool_calls": round(agent_tc / agent_steps_cases, 2) if agent_steps_cases else None,
            "agent_tokens_per_pass": (round(agent_tokens / agent_passed, 1)
                                      if agent_passed else None),
        }
        rows.append(row)
    # 警告：同套件的整体指纹/seed 在不同端点间不一致（通过率需确认同题后再比）
    # 注意：整次运行覆盖的套件范围不同（例如一次 --suite tier2 vs 分套件各跑一次）也会让整体指纹不同，
    # 并不必然说明题目不同；因此提示先用 eval-compare 按 case_key + check + prompt_sha 校验配对。
    for suite in suite_order:
        fps = {(r["suites"][suite].get("dataset_fingerprint"), r["suites"][suite].get("seed"))
               for r in rows if suite in r["suites"]}
        if len(fps) > 1:
            warnings.append("套件 %s 在不同端点选中的运行 seed/整体指纹不一致（%s）：可能是口径不同，"
                            "也可能只是整次运行覆盖的套件范围不同；请用 eval-compare 校验同题配对后再下结论" % (
                                suite, ", ".join(str(x) for x in sorted(fps, key=str)[:4])))
    return {"endpoints": rows, "suites": suite_order, "warnings": warnings,
            "selection": "每个（端点 × 套件）优先 repeat=1、题量最多的 ok 运行；题量相同取最新"}


def _pct(x):
    return "%.0f%%" % (100.0 * float(x or 0.0))


def _tok(n):
    n = int(n or 0)
    if n >= 1_000_000:
        return "%.2fM" % (n / 1e6)
    if n >= 10_000:
        return "%.1fk" % (n / 1e3)
    return str(n)


def render_board(board) -> str:
    rows = board.get("endpoints") or []
    if not rows:
        return "（暂无已完成的评测运行，先 eval <端点> --suite ...）"
    suites = board.get("suites") or []
    lines = []
    lines.append("横向对比看板（%s）" % board.get("selection"))
    lines.append("")
    short = {"jsonschema_bench": "JSONSchema", "aime": "AIME", "supergpqa": "SuperGPQA",
             "longctx_agg": "长ctx聚合"}
    head = ["端点"] + ["%s" % short.get(s, s) for s in suites] + ["合计"]
    table = []
    for r in rows:
        cells = [r["endpoint"]]
        for s in suites:
            v = r["suites"].get(s)
            cells.append("%s %d/%d" % (_pct(v["pass_rate"]), v["passed"], v["cases"]) if v else "-")
        t = r["total"]
        cells.append("%s %d/%d" % (_pct(t["pass_rate"]), t["passed"], t["cases"]))
        table.append(cells)
    widths = [len(h) for h in head]
    for row in table:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    fmt = lambda vals: "  ".join(str(v).ljust(widths[i]) for i, v in enumerate(vals))
    lines.append(fmt(head))
    lines.append(fmt(["-" * w for w in widths]))
    for row in table:
        lines.append(fmt(row))
    lines.append("")
    lines.append("效率 / 成本 / 稳定（合计口径）")
    lines.append("%-26s %7s %9s %7s %8s %9s %8s %7s" % (
        "端点", "通过率", "截断率", "tokens/对", "推理%", "CoT中位", "均CoT tok", "均延迟s"))
    for r in rows:
        t = r["total"]
        lines.append("%-26s %7s %7s %9s %7s %8s %9s %8.2f" % (
            r["endpoint"], _pct(t["pass_rate"]), _pct(t["truncated_rate"]),
            _tok(t["tokens_per_pass"]) if t["tokens_per_pass"] is not None else "-",
            _pct(t["reasoning_share"]),
            _tok(t["reasoning_median"]) if t.get("reasoning_median") is not None else "-",
            _tok(t.get("reasoning_mean")) if t.get("reasoning_mean") is not None else "-",
            t["avg_latency_s"]))
    lines.append("")
    lines.append("各套件思考长度（CoT 中位 reasoning tok / 题；括号内为推理占 completion 比例）")
    cot_head = ["端点"] + ["%s" % short.get(s, s) for s in suites] + ["合计"]
    cot_table = []
    for r in rows:
        cells = [r["endpoint"]]
        for s in suites:
            v = r["suites"].get(s)
            if v and v.get("reasoning_median") is not None:
                cells.append("%s (%s)" % (_tok(v["reasoning_median"]), _pct(v.get("reasoning_share"))))
            elif v:
                cells.append("-%s" % (" (%s)" % _pct(v.get("reasoning_share")) if v.get("reasoning_share") else ""))
            else:
                cells.append("-")
        t = r["total"]
        if t.get("reasoning_median") is not None:
            cells.append("%s (%s)" % (_tok(t["reasoning_median"]), _pct(t["reasoning_share"])))
        else:
            cells.append("- (%s)" % _pct(t["reasoning_share"]))
        cot_table.append(cells)
    cw = [len(h) for h in cot_head]
    for row in cot_table:
        for i, c in enumerate(row):
            cw[i] = max(cw[i], len(c))
    cfmt = lambda vals: "  ".join(str(v).ljust(cw[i]) for i, v in enumerate(vals))
    lines.append(cfmt(cot_head))
    lines.append(cfmt(["-" * w for w in cw]))
    for row in cot_table:
        lines.append(cfmt(row))
    lines.append("")
    lines.append("每端点选中的运行：")
    for r in rows:
        lines.append("  %-26s %s" % (r["endpoint"], "  ".join(
            "%s=%s" % (s, rid) for s, rid in r["runs"].items())))
    for w in board.get("warnings") or []:
        lines.append("⚠ " + w)
    lines.append("")
    lines.append("说明：tokens/对 = 总 token ÷ 通过题数（做对一题的平均 token 成本）；"
                 "CoT中位/均CoT tok = 逐题 reasoning_tokens 的中位数/均值（思考长度，越高想得越长）；"
                 "推理% = reasoning_tokens ÷ completion_tokens；合计只汇总该端点已选中的套件，"
                 "各端点覆盖的套件列不同时合计不可直接比较；"
                 "推荐用 eval-compare <A> <B> 看同题配对差异、CoT比与 McNemar p。")
    return "\n".join(lines)
