# -*- coding: utf-8 -*-
"""评测报告：单次运行文本渲染 + 两次运行按 case_key 配对的统计对比。"""
import math
import statistics

from . import SUITE_LABELS, SUITE_NAMES


def _pct(x):
    return "%.1f%%" % (100.0 * float(x or 0.0))


def _fmt_tok(n):
    n = int(n or 0)
    if n >= 1_000_000:
        return "%.2fM" % (n / 1e6)
    if n >= 10_000:
        return "%.1fk" % (n / 1e3)
    return str(n)


def render_run(run: dict, failures_only=False, max_failures=30) -> str:
    """把一次 eval_run（含 summary）渲染成终端文本。"""
    lines = []
    s = run.get("summary") or {}
    ep = s.get("endpoint") or {}
    lines.append("评测运行 %s  状态=%s" % (run.get("id"), run.get("status")))
    lines.append("  端点: %s  模型: %s" % (run.get("endpoint") or "-", run.get("model") or "-"))
    if ep.get("base_url"):
        lines.append("  Base: %s  供应商: %s" % (ep.get("base_url"), ep.get("provider") or "-"))
    lines.append("  开始: %s  结束: %s  耗时: %ss" % (
        run.get("started_at") or "-", run.get("finished_at") or "-",
        s.get("duration_s", "-")))
    cfg = run.get("config") or {}
    lines.append("  配置: seed=%s limit=%s repeat=%s conc=%s temperature=%s 指纹=%s" % (
        cfg.get("seed"), cfg.get("limit"), cfg.get("repeat"), cfg.get("conc"),
        cfg.get("temperature"), cfg.get("dataset_fingerprint") or "-"))
    if run.get("error"):
        lines.append("  错误: %s" % run["error"])

    suites = s.get("suites") or {}
    if suites:
        lines.append("")
        lines.append("%-20s %6s %7s %8s %7s %6s %6s %6s %9s %9s %9s %8s" % (
            "套件", "题数", "通过", "通过率", "平均分", "错误", "不支持", "截断",
            "prompt", "completion", "推理tok", "均延迟s"))
        for name in [n for n in SUITE_NAMES if n in suites] + [n for n in suites if n not in SUITE_NAMES]:
            v = suites[name]
            lines.append("%-20s %6d %7d %8s %7.3f %6d %6d %6d %9s %9s %9s %8.2f" % (
                name, v.get("cases", 0), v.get("passed", 0), _pct(v.get("pass_rate")),
                float(v.get("score") or 0.0), v.get("errors", 0), v.get("unsupported", 0),
                v.get("truncated", 0), _fmt_tok(v.get("prompt_tokens")),
                _fmt_tok(v.get("completion_tokens")), _fmt_tok(v.get("reasoning_tokens")),
                float(v.get("avg_latency_s") or 0.0)))
            bk = v.get("by_kind") or {}
            if len(bk) > 1:
                parts = ["%s %d/%d" % (k, int(x.get("passed", 0)), int(x.get("cases", 0)))
                         for k, x in bk.items()]
                lines.append("    kinds: " + "  ".join(parts))
            if v.get("est_cost") is not None:
                lines.append("    估算成本: ¥%.4f" % float(v["est_cost"]))
        t = s.get("totals") or {}
        if t:
            lines.append("-" * 112)
            tot_score = (sum(float(v.get("score") or 0.0) * int(v.get("cases") or 0)
                             for v in suites.values()) / t["cases"]) if t.get("cases") else 0.0
            lines.append("%-20s %6d %7d %8s %7.3f %6d %6d %6d %9s %9s %9s %8.2f" % (
                "合计", t.get("cases", 0), t.get("passed", 0), _pct(t.get("pass_rate")),
                tot_score,
                t.get("errors", 0), t.get("unsupported", 0), t.get("truncated", 0),
                _fmt_tok(t.get("prompt_tokens")), _fmt_tok(t.get("completion_tokens")),
                _fmt_tok(t.get("reasoning_tokens")), float(t.get("avg_latency_s") or 0.0)))
            if t.get("est_cost") is not None:
                lines.append("  估算总成本: ¥%.4f（按端点 price_in/price_out 元/百万 token）" % float(t["est_cost"]))
            lines.append("  总 token: %s（其中推理 token %s，占 completion 的 %s）" % (
                t.get("total_tokens", 0), t.get("reasoning_tokens", 0),
                _pct((t.get("reasoning_tokens") or 0) / t["completion_tokens"])
                if t.get("completion_tokens") else "-"))
        lines.append("")

    if failures_only:
        cases = run.get("cases") or []
        fails = [c for c in cases if not (c.get("score") or {}).get("pass")]
        lines.append("未通过用例（%d / %d）:" % (len(fails), len(cases)))
        for c in fails[:max_failures]:
            sc = c.get("score") or {}
            bad = [ch for ch in (sc.get("checks") or []) if not ch.get("pass")]
            detail = "; ".join(
                "%s→%s" % (ch.get("name") or "?", str(ch.get("detail") or ch.get("reason") or "fail")[:120])
                for ch in bad[:4]) or (sc.get("detail") or "")
            lines.append("  [%s] %s (%s/%s) score=%.2f  %s" % (
                c.get("suite"), c.get("case_key"), c.get("status"), c.get("kind") or "-",
                float(sc.get("score") or 0.0), detail))
            resp = c.get("response") or {}
            if resp.get("error"):
                lines.append("       error: %s" % str(resp.get("error"))[:200])
            elif resp.get("tool_calls") is not None and c.get("suite") in ("bfcl",):
                lines.append("       tool_calls: %s" % str(resp.get("tool_calls"))[:260])
            elif resp.get("content") is not None:
                lines.append("       content: %s" % str(resp.get("content"))[:260].replace("\n", "⏎"))
            elif resp.get("replies"):
                lines.append("       replies[-1]: %s" % str(resp["replies"][-1])[:260].replace("\n", "⏎"))
        if len(fails) > max_failures:
            lines.append("  ... 其余 %d 条省略（--max-failures 调整或查看原始 JSONL）" % (len(fails) - max_failures))
    return "\n".join(lines)


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar 精确检验（双侧二项检验）：b/c 为两运行不一致的配对用例数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def _paired_stats(pairs):
    """pairs: [(a_case, b_case)]；返回配对统计。"""
    n = len(pairs)
    a_only = b_only = both_pass = both_fail = 0
    both_ok = 0
    a_scores, b_scores = [], []
    tok_ratio, dur_ratio, pass_tok = [], [], []
    for a, b in pairs:
        ap = bool((a.get("score") or {}).get("pass"))
        bp = bool((b.get("score") or {}).get("pass"))
        if ap and bp:
            both_pass += 1
        elif ap and not bp:
            a_only += 1
        elif bp and not ap:
            b_only += 1
        else:
            both_fail += 1
        a_s = float((a.get("score") or {}).get("score") or 0.0)
        b_s = float((b.get("score") or {}).get("score") or 0.0)
        a_scores.append(a_s)
        b_scores.append(b_s)
        at = (a.get("response") or {}).get("usage") or {}
        bt = (b.get("response") or {}).get("usage") or {}
        at_tok = at.get("total_tokens") or ((at.get("prompt_tokens") or 0) + (at.get("completion_tokens") or 0))
        bt_tok = bt.get("total_tokens") or ((bt.get("prompt_tokens") or 0) + (bt.get("completion_tokens") or 0))
        if at_tok and bt_tok:
            tok_ratio.append(at_tok / bt_tok)
            if ap and bp:
                pass_tok.append(at_tok / bt_tok)
        ad = (a.get("response") or {}).get("latency_s")
        bd = (b.get("response") or {}).get("latency_s")
        if ad and bd:
            dur_ratio.append(ad / bd)
        if ap == bp:
            both_ok += 1
    a_pass = a_only + both_pass
    b_pass = b_only + both_pass
    disagree = a_only + b_only
    return {
        "n_paired": n,
        "a_pass": a_pass, "b_pass": b_pass,
        "a_pass_rate": round(a_pass / n, 4) if n else 0.0,
        "b_pass_rate": round(b_pass / n, 4) if n else 0.0,
        "delta_pass_rate": round((b_pass - a_pass) / n, 4) if n else 0.0,
        "a_only": a_only, "b_only": b_only,
        "both_pass": both_pass, "both_fail": both_fail,
        "agree_rate": round(both_ok / n, 4) if n else 0.0,
        "mcnemar_p": round(mcnemar_exact(a_only, b_only), 6),
        "a_mean_score": round(sum(a_scores) / n, 4) if n else 0.0,
        "b_mean_score": round(sum(b_scores) / n, 4) if n else 0.0,
        "delta_mean_score": round((sum(b_scores) - sum(a_scores)) / n, 4) if n else 0.0,
        "median_token_ratio_a_over_b": _median(tok_ratio),
        "median_token_ratio_when_both_pass": _median(pass_tok),
        "median_latency_ratio_a_over_b": _median(dur_ratio),
    }


def _by_key(cases):
    return {c["case_key"]: c for c in cases}


def compare_runs(store, run_a_id: str, run_b_id: str, with_cases: bool = True) -> dict:
    """按 case_key 配对比较两次评测（A 为基线，B 为对照）。"""
    ra = store.get_eval_run(run_a_id, with_cases=with_cases)
    rb = store.get_eval_run(run_b_id, with_cases=with_cases)
    if ra is None:
        raise ValueError("评测运行不存在: %s" % run_a_id)
    if rb is None:
        raise ValueError("评测运行不存在: %s" % run_b_id)
    if not with_cases or ra.get("cases") is None or rb.get("cases") is None:
        ca = store.get_eval_cases(run_a_id)
        cb = store.get_eval_cases(run_b_id)
    else:
        ca, cb = ra["cases"], rb["cases"]
    ka, kb = _by_key(ca), _by_key(cb)
    sa = ra.get("summary") or {}
    sb = rb.get("summary") or {}
    fa = (ra.get("config") or {}).get("dataset_fingerprint") or sa.get("dataset_fingerprint")
    fb = (rb.get("config") or {}).get("dataset_fingerprint") or sb.get("dataset_fingerprint")

    # 可配对 = 同一 case_key，且两边落库的 check（约束定义）与题面摘要一致；
    # 任一不一致说明是不同题目/选项，不能逐题配对（旧记录无 prompt_sha 时只比 check）
    paired_keys, check_mismatch, prompt_mismatch = [], [], []
    for k in [x for x in ka if x in kb]:
        pa = ka[k].get("payload") or {}
        pb = kb[k].get("payload") or {}
        ca_c, cb_c = pa.get("check"), pb.get("check")
        if ca_c is not None and cb_c is not None and ca_c != cb_c:
            check_mismatch.append(k)
        elif pa.get("prompt_sha") and pb.get("prompt_sha") and \
                pa.get("prompt_sha") != pb.get("prompt_sha"):
            prompt_mismatch.append(k)
        else:
            paired_keys.append(k)
    paired_set = set(paired_keys)
    unpaired_a = [k for k in ka if k not in paired_set]
    unpaired_b = [k for k in kb if k not in paired_set]

    warnings = []
    if fa and fb and (fa != fb or (ra.get("config") or {}).get("seed") != (rb.get("config") or {}).get("seed")):
        warnings.append("两次运行的数据集指纹不一致（%s vs %s；A 独有 %d 条 / B 独有 %d 条）："
                        "seed、套件范围、limit 或题目/题面有改动；只对共同且 check 一致的用例逐题配对，未配对的用例不计入统计"
                        % (fa, fb, len(unpaired_a), len(unpaired_b)))
    if check_mismatch:
        warnings.append("有 %d 条同 case_key 用例的约束定义（check）不一致（如题目数据或判分条件不同），已排除配对: %s"
                        % (len(check_mismatch), ", ".join(check_mismatch[:6])))
    if prompt_mismatch:
        warnings.append("有 %d 条同 case_key 用例的题面（prompt）不一致（题目修过），已排除配对: %s"
                        % (len(prompt_mismatch), ", ".join(prompt_mismatch[:6])))
    rep_a = int((ra.get("config") or {}).get("repeat") or 1)
    rep_b = int((rb.get("config") or {}).get("repeat") or 1)
    if rep_a > 1 or rep_b > 1:
        warnings.append("repeat>1（A=%d, B=%d）：同一用例的多次采样按 case_key#rN 逐条配对，样本并不独立，p 值仅供参照"
                        % (rep_a, rep_b))
    for tag, r in (("A", ra), ("B", rb)):
        st = r.get("status")
        if st and st != "ok":
            warnings.append("%s 运行状态为 %s（未完整跑完，如被中断/出错/仍在运行）：只对该次已落库的用例配对，样本不完整，通过率不可与完整运行直接比较"
                            % (tag, st))

    suites_cmp = {}
    totals_pairs = []
    all_suites = []
    for n in list(SUITE_NAMES) + [x for x in set(list(sa.get("suites") or {}) + list(sb.get("suites") or {})) if x not in SUITE_NAMES]:
        if n in (sa.get("suites") or {}) or n in (sb.get("suites") or {}):
            all_suites.append(n)
    for name in all_suites:
        pairs = [(ka[k], kb[k]) for k in paired_keys if ka[k].get("suite") == name]
        totals_pairs.extend(pairs)
        st = _paired_stats(pairs)
        st["label"] = SUITE_LABELS.get(name, name)
        # 未配对数量（该套件在两次运行中各自出现但没配上的）
        st["a_only_cases"] = sum(1 for k in unpaired_a if ka[k].get("suite") == name)
        st["b_only_cases"] = sum(1 for k in unpaired_b if kb[k].get("suite") == name)
        # 汇总 token 对比（全量，不受配对影响）
        ta = (sa.get("suites") or {}).get(name) or {}
        tb = (sb.get("suites") or {}).get(name) or {}
        st["a_tokens"] = ta.get("total_tokens", 0)
        st["b_tokens"] = tb.get("total_tokens", 0)
        st["a_reasoning_tokens"] = ta.get("reasoning_tokens", 0)
        st["b_reasoning_tokens"] = tb.get("reasoning_tokens", 0)
        st["a_avg_latency_s"] = ta.get("avg_latency_s", 0.0)
        st["b_avg_latency_s"] = tb.get("avg_latency_s", 0.0)
        suites_cmp[name] = st
    total = _paired_stats(totals_pairs)
    return {
        "a": {"id": run_a_id, "endpoint": ra.get("endpoint"), "model": ra.get("model"),
              "status": ra.get("status"), "finished_at": ra.get("finished_at"),
              "dataset_fingerprint": fa, "config": ra.get("config"),
              "totals": sa.get("totals") or {}, "duration_s": sa.get("duration_s")},
        "b": {"id": run_b_id, "endpoint": rb.get("endpoint"), "model": rb.get("model"),
              "status": rb.get("status"), "finished_at": rb.get("finished_at"),
              "dataset_fingerprint": fb, "config": rb.get("config"),
              "totals": sb.get("totals") or {}, "duration_s": sb.get("duration_s")},
        "suites": suites_cmp,
        "total": total,
        "unpaired_a": len(unpaired_a),
        "unpaired_b": len(unpaired_b),
        "check_mismatch": len(check_mismatch),
        "prompt_mismatch": len(prompt_mismatch),
        "warnings": warnings,
    }


def render_compare(cmp: dict) -> str:
    a, b = cmp["a"], cmp["b"]
    lines = []
    lines.append("配对对比：A=%s（基线）  vs  B=%s（对照）" % (a["id"], b["id"]))
    lines.append("  A: 端点=%s 模型=%s 完成=%s 通过率=%s (%d/%d) tokens=%s" % (
        a["endpoint"], a["model"], a.get("finished_at") or "-",
        _pct((a.get("totals") or {}).get("pass_rate")), (a.get("totals") or {}).get("passed", 0),
        (a.get("totals") or {}).get("cases", 0), _fmt_tok((a.get("totals") or {}).get("total_tokens"))))
    lines.append("  B: 端点=%s 模型=%s 完成=%s 通过率=%s (%d/%d) tokens=%s" % (
        b["endpoint"], b["model"], b.get("finished_at") or "-",
        _pct((b.get("totals") or {}).get("pass_rate")), (b.get("totals") or {}).get("passed", 0),
        (b.get("totals") or {}).get("cases", 0), _fmt_tok((b.get("totals") or {}).get("total_tokens"))))
    for w in cmp.get("warnings") or []:
        lines.append("  ⚠ " + w)
    if cmp.get("unpaired_a") or cmp.get("unpaired_b"):
        lines.append("  未配对: A 独有 %d 条, B 独有 %d 条%s" % (
            cmp.get("unpaired_a", 0), cmp.get("unpaired_b", 0),
            ("（其中同 case_key 但 check 不同被排除 %d 条、题面不同被排除 %d 条）"
             % (cmp.get("check_mismatch", 0), cmp.get("prompt_mismatch", 0)))
            if (cmp.get("check_mismatch") or cmp.get("prompt_mismatch")) else ""))
    lines.append("")
    lines.append("%-20s %5s | %7s %7s %7s | %5s %5s %5s %5s | %8s | %7s %7s | %7s" % (
        "套件", "配对数", "A通过率", "B通过率", "ΔB-A", "A独胜", "B独胜", "同过", "同败",
        "McNemar p", "分Δ", "token比", "延迟比"))
    for name, v in cmp["suites"].items():
        if not v["n_paired"]:
            lines.append("%-20s   无配对用例（A 独有 %d / B 独有 %d；tokens A=%s B=%s）" % (
                name, v.get("a_only_cases", 0), v.get("b_only_cases", 0),
                _fmt_tok(v.get("a_tokens")), _fmt_tok(v.get("b_tokens"))))
            continue
        lines.append("%-20s %5d | %7s %7s %+7s | %5d %5d %5d %5d | %8.4f | %+7.3f %7s | %7s  (tok A=%s B=%s)" % (
            name, v["n_paired"], _pct(v["a_pass_rate"]), _pct(v["b_pass_rate"]),
            _pct(v["delta_pass_rate"]), v["a_only"], v["b_only"], v["both_pass"], v["both_fail"],
            v["mcnemar_p"], v["delta_mean_score"],
            ("%.2f" % v["median_token_ratio_a_over_b"]) if v["median_token_ratio_a_over_b"] is not None else "-",
            ("%.2f" % v["median_latency_ratio_a_over_b"]) if v["median_latency_ratio_a_over_b"] is not None else "-",
            _fmt_tok(v.get("a_tokens")), _fmt_tok(v.get("b_tokens"))))
    t = cmp["total"]
    lines.append("-" * 124)
    if not t["n_paired"]:
        lines.append("合计: 没有任何可配对的用例（两次运行的数据集指纹与套件不一致；A 独有 %d 条, B 独有 %d 条）" % (
            cmp.get("unpaired_a", 0), cmp.get("unpaired_b", 0)))
    else:
        lines.append("%-20s %5d | %7s %7s %+7s | %5d %5d %5d %5d | %8.4f | %+7.3f %7s | %7s" % (
            "合计", t["n_paired"], _pct(t["a_pass_rate"]), _pct(t["b_pass_rate"]),
            _pct(t["delta_pass_rate"]), t["a_only"], t["b_only"], t["both_pass"], t["both_fail"],
            t["mcnemar_p"], t["delta_mean_score"],
            ("%.2f" % t["median_token_ratio_a_over_b"]) if t["median_token_ratio_a_over_b"] is not None else "-",
            ("%.2f" % t["median_latency_ratio_a_over_b"]) if t["median_latency_ratio_a_over_b"] is not None else "-"))
    lines.append("")
    lines.append("说明: 配对 = 同一 case_key（数据集由 seed 决定，指纹相同才逐题对齐）；")
    lines.append("      A独胜/B独胜 = 仅一方通过的用例数，McNemar 精确二项检验双侧 p；")
    lines.append("      token比/延迟比 = 同一题上 A/B 的中位数比值（>1 表示 A 更耗 token / 更慢）；")
    lines.append("      分Δ = 平均部分分差（B-A）；通过率差 ΔB-A 为正表示 B 更好。")
    return "\n".join(lines)
