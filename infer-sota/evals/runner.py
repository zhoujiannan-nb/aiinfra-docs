# -*- coding: utf-8 -*-
"""评测编排：建用例 → 并发请求端点 → 程序化打分 → 落库（eval_runs / eval_cases）+ 原始 JSONL。

一次 run = 选定套件 × 可选 --limit × 可选 --repeat（重复采样测方差）。
精简口径（2026-12-24 起）：单层 4 个套件 172 题 = supergpqa 100 + aime 40 + longctx_agg 12 +
jsonschema_bench 20（`open`/`tier1`/`all` 均指全套）。打分只依赖程序化 checker（对齐官方规则）。
支持 `resume_id` 续跑：跳过已落库 case_key，只补跑缺失用例，并用全量用例重算 summary。
"""
import hashlib
import json
import os
import statistics
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait

from . import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, SUITE_LABELS, SUITE_NAMES
from . import suites as suites_mod
from .client import ChatClient

RAW_KEEP_REASONING_CHARS = 4000
RAW_KEEP_REPLY_CHARS = 4000
RAW_INCLUDE_PROMPT_MAX_CHARS = 12000


def gen_eval_id(store) -> str:
    """评测运行唯一 ID：E + yyyymmddHHMMSSmmm（撞车自动顺延 + uuid 兜底）。"""
    for _ in range(60):
        t = time.time()
        rid = "E" + time.strftime("%Y%m%d%H%M%S") + "%03d" % int(t % 1 * 1000)
        if not store.has_eval_run(rid):
            return rid
        time.sleep(0.003)
    return "E" + time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]


def client_from_endpoint(ep: dict, timeout=600) -> ChatClient:
    return ChatClient(ep["base_url"], ep.get("api_key") or "", ep["model"],
                      timeout=timeout)


def _case_prompt_chars(case) -> int:
    if case.get("turns"):
        return sum(len(t) for t in case["turns"])
    return sum(len(m.get("content") or "") for m in case.get("messages") or [])


def _case_prompt_snapshot(case):
    """小用例才把 prompt 原文写进轨迹；长上下文只保留 meta。"""
    if _case_prompt_chars(case) > RAW_INCLUDE_PROMPT_MAX_CHARS:
        return None
    if case.get("turns"):
        return {"turns": case["turns"]}
    return {"messages": case.get("messages")}


def execute_case(client: ChatClient, case: dict, temperature: float, timeout_params=None,
                 extra=None):
    """执行单个用例（单轮或多轮脚本对话），返回统一 output dict。

    extra : 可选 dict（来自 endpoint.extra.req_params），端点级请求扩展参数（如
            {"reasoning_effort": "high"}），原样并入每个请求 body；不覆盖
            temperature / max_tokens / top_p / seed 等显式参数。
    """
    req = dict(case.get("request") or {})
    params = {"temperature": temperature}
    for k in ("max_tokens", "tools", "tool_choice", "response_format", "top_p", "seed"):
        if req.get(k) is not None:
            params[k] = req[k]
    if params.get("max_tokens") is None:
        params["max_tokens"] = DEFAULT_MAX_TOKENS.get(case["suite"], 2048)
    if isinstance(extra, dict) and extra:
        params["extra"] = dict(extra)

    # 多步 Agent 任务：套件模块自带 run_agent（工具循环），不走单轮/固定脚本多轮
    if case.get("agent"):
        mod = suites_mod.MODULES.get(case.get("suite"))
        fn = getattr(mod, "run_agent", None)
        if callable(fn):
            return fn(client, case, temperature=temperature, params=params)
        return {
            "ok": False, "error": "suite %r 未实现 run_agent（agent 用例无法执行）" % case.get("suite"),
            "error_type": "unsupported", "status_code": None,
            "content": "", "reasoning": "", "tool_calls": [], "finish_reason": None,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                      "reasoning_tokens": 0},
            "latency_s": 0.0, "attempts": 0, "requests": 0, "turns": 0,
            "replies": [], "finish_reasons": [], "truncated": False,
        }

    turns = case.get("turns")
    if turns:
        messages = []
        replies, finish_reasons = [], []
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                       "reasoning_tokens": 0}
        t0 = time.perf_counter()
        requests_n = 0
        last = None
        for i, user_text in enumerate(turns):
            messages.append({"role": "user", "content": user_text})
            last = client.chat(messages, **params)
            requests_n += 1
            for k in usage_total:
                usage_total[k] += int((last.usage or {}).get(k) or 0)
            if not last.ok:
                return {
                    "ok": False, "error": last.error, "error_type": last.error_type,
                    "status_code": last.status_code,
                    "content": "", "reasoning": "", "tool_calls": [],
                    "finish_reason": last.finish_reason,
                    "usage": usage_total, "latency_s": round(time.perf_counter() - t0, 3),
                    "attempts": requests_n, "requests": requests_n, "turns": i + 1,
                    "replies": replies, "finish_reasons": finish_reasons,
                    "truncated": any(fr == "length" for fr in finish_reasons),
                    "failed_turn": i + 1,
                }
            replies.append(last.content or "")
            finish_reasons.append(last.finish_reason)
            messages.append({"role": "assistant", "content": last.content or ""})
        return {
            "ok": True, "error": None, "error_type": None, "status_code": 200,
            "content": last.content or "", "reasoning": last.reasoning or "",
            "tool_calls": last.tool_calls or [], "finish_reason": last.finish_reason,
            "usage": usage_total, "latency_s": round(time.perf_counter() - t0, 3),
            "attempts": requests_n, "requests": requests_n, "turns": len(turns),
            "replies": replies, "finish_reasons": finish_reasons,
            "truncated": any(fr == "length" for fr in finish_reasons),
        }

    r = client.chat(case.get("messages") or [], **params)
    usage = dict(r.usage or {})
    return {
        "ok": bool(r.ok), "error": r.error, "error_type": r.error_type,
        "status_code": r.status_code,
        "content": r.content or "", "reasoning": r.reasoning or "",
        "tool_calls": r.tool_calls or [], "finish_reason": r.finish_reason,
        "usage": usage, "latency_s": round(float(r.latency_s or 0.0), 3),
        "attempts": r.attempts or 1, "requests": 1, "turns": 1,
        "replies": [r.content or ""] if r.ok else [],
        "finish_reasons": [r.finish_reason] if r.ok else [],
        "truncated": r.finish_reason == "length",
    }


def _prompt_of(case):
    """题面载荷：单轮用 messages，多轮用 turns（不含 request/check）。"""
    return case.get("messages") if case.get("messages") is not None else case.get("turns")


def prompt_digest(case) -> str:
    """题面摘要（12 位）：eval-compare 用它判断同 case_key 的两条记录题干是否一致。"""
    raw = json.dumps(_prompt_of(case), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _prompt_chars_of(prompt) -> int:
    """题面字符数：prompt 为 {"turns":[...]} 或 {"messages":[...]} 快照。"""
    turns = prompt.get("turns")
    if turns is not None:
        return sum(len(t) for t in turns)
    return sum(len(m.get("content") or "") for m in prompt.get("messages") or [])


def case_row_from_raw(rec: dict, raw_file: str) -> dict:
    """把 data/evals/<run>/<suite>.jsonl 的一条轨迹记录还原成 eval_cases 行。

    用于补建缺失的逐用例落库记录（例：运行记录曾被删除导致外键落库失败，summary 有通过率
    但 eval_cases 为空）。长上下文题面不写入轨迹（prompt=null），这类记录无法还原
    prompt_sha/prompt_chars，其余字段（score / response / meta / check）都来自原始轨迹。
    """
    prompt = rec.get("prompt")
    payload = {"meta": rec.get("meta") or {}, "check": rec.get("check") or {}}
    if isinstance(prompt, dict):
        body = prompt.get("turns") if prompt.get("turns") is not None else prompt.get("messages")
        if body is not None:
            raw = json.dumps(body, sort_keys=True, ensure_ascii=False)
            payload["prompt_sha"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
            payload["prompt_chars"] = _prompt_chars_of(prompt)
    out = rec.get("output") or {}
    response = {k: out.get(k) for k in (
        "ok", "error", "error_type", "status_code", "content", "reasoning", "tool_calls",
        "finish_reason", "usage", "latency_s", "attempts", "turns", "replies", "truncated",
        "steps", "tool_calls_total", "tool_errors", "agent_result")}
    if response.get("reasoning") is not None:
        response["reasoning"] = str(response["reasoning"])[:RAW_KEEP_REASONING_CHARS]
    if response.get("replies") is not None:
        response["replies"] = [str(x)[:RAW_KEEP_REPLY_CHARS] for x in response["replies"]]
    return {
        "run_id": rec.get("run_id"), "case_key": rec.get("case_key"),
        "suite": rec.get("suite") or "", "kind": rec.get("kind") or "",
        "status": rec.get("status") or "ok",
        "payload": payload, "response": response, "score": rec.get("score") or {},
        "raw_file": raw_file or "", "duration_s": out.get("latency_s"),
    }


def dataset_fingerprint(cases_by_suite: dict, seed: int, repeat: int) -> str:
    """数据集指纹：覆盖题号/类型/题面/评分规则/meta + seed + repeat。

    题面（messages/turns）也参与哈希：任何 prompt 改动都会换指纹，
    eval-compare 才不会把“题干不同但 case_key 相同”的两次运行静默配对。
    """
    h = hashlib.sha256()
    for name in sorted(cases_by_suite):
        for c in cases_by_suite[name]:
            h.update(json.dumps([c["case_key"], c["suite"], c.get("kind"),
                                 _prompt_of(c), c.get("request"),
                                 c.get("check"), c.get("meta")],
                                sort_keys=True, ensure_ascii=False).encode("utf-8"))
            h.update(b"\n")
    h.update(("seed=%s;repeat=%s" % (seed, repeat)).encode("utf-8"))
    return h.hexdigest()[:16]


def build_plan(suites, seed=0, limit=None, options=None):
    """只构建用例（不请求 API），返回 {suite: [case]}。"""
    out = {}
    for name in suites:
        out[name] = suites_mod.build_cases(name, seed=seed, limit=limit, options=options)
    return out


def plan_summary(cases_by_suite: dict) -> dict:
    plan = {}
    for name, cases in cases_by_suite.items():
        kinds = {}
        for c in cases:
            kinds[c.get("kind") or "-"] = kinds.get(c.get("kind") or "-", 0) + 1
        plan[name] = {
            "label": SUITE_LABELS.get(name, name),
            "cases": len(cases),
            "kinds": kinds,
            "sample_keys": [c["case_key"] for c in cases[:4]],
            "approx_prompt_chars": sum(_case_prompt_chars(c) for c in cases),
        }
    return plan


def _new_suite_acc():
    return {"cases": 0, "passed": 0, "score_sum": 0.0, "errors": 0, "unsupported": 0,
            "truncated": 0, "requests": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
            "total_tokens": 0, "latency_sum": 0.0, "steps": 0, "tool_calls": 0,
            "tool_errors": 0, "by_kind": {},
            # 逐题思考长度样本（只有拿到 usage.completion_tokens>0 的用例才计入）
            "reasoning_list": [], "completion_list": []}


def _acc_add(acc, kind, output, score, status):
    acc["cases"] += 1
    acc["passed"] += 1 if score.get("pass") else 0
    acc["score_sum"] += float(score.get("score") or 0.0)
    acc["errors"] += 1 if status == "error" else 0
    acc["unsupported"] += 1 if status == "unsupported" else 0
    acc["truncated"] += 1 if output.get("truncated") else 0
    acc["requests"] += int(output.get("requests") or 1)
    # 只有多步 agent 套件才有 steps（单轮/多轮对话的 turns 不算 agent 步数）
    if output.get("steps") is not None:
        acc["steps"] += int(output.get("steps") or 0)
    acc["tool_calls"] += int(output.get("tool_calls_total") or 0)
    acc["tool_errors"] += int(output.get("tool_errors") or 0)
    u = output.get("usage") or {}
    for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        acc[k] += int(u.get(k) or 0)
    comp = int(u.get("completion_tokens") or 0)
    if comp > 0:
        acc["reasoning_list"].append(int(u.get("reasoning_tokens") or 0))
        acc["completion_list"].append(comp)
    acc["latency_sum"] += float(output.get("latency_s") or 0.0)
    bk = acc["by_kind"].setdefault(kind or "-", {"cases": 0, "passed": 0, "score_sum": 0.0})
    bk["cases"] += 1
    bk["passed"] += 1 if score.get("pass") else 0
    bk["score_sum"] += float(score.get("score") or 0.0)


def _cot_fields(reasoning_list, completion_list, reasoning_tokens, completion_tokens,
                cases, truncated):
    """思考长度（CoT）统计：逐题 reasoning_tokens 的中位/均值、占总输出比例、截断率。"""
    n = len(reasoning_list)
    return {
        "cot_cases": n,
        "reasoning_median": round(statistics.median(reasoning_list), 1) if n else None,
        "reasoning_mean": round(sum(reasoning_list) / n, 1) if n else None,
        "completion_median": round(statistics.median(completion_list), 1) if n else None,
        "completion_mean": round(sum(completion_list) / n, 1) if n else None,
        "reasoning_share": (round(reasoning_tokens / float(completion_tokens), 4)
                            if completion_tokens else 0.0),
        "truncated_rate": round(truncated / float(cases), 4) if cases else 0.0,
    }


def _finalize_summary(accs: dict, cases_by_suite: dict, ep: dict, seed, limit, repeat,
                      temperature, options, fp, duration_s) -> dict:
    price_in = ep.get("price_in")
    price_out = ep.get("price_out")
    suites_out = {}
    tot = {"cases": 0, "passed": 0, "errors": 0, "unsupported": 0, "truncated": 0,
           "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
           "reasoning_tokens": 0, "total_tokens": 0, "latency_sum": 0.0, "est_cost": 0.0,
           "steps": 0, "tool_calls": 0, "tool_errors": 0,
           "reasoning_list": [], "completion_list": []}
    for name in [n for n in SUITE_NAMES if n in accs] + [n for n in accs if n not in SUITE_NAMES]:
        a = accs[name]
        n = a["cases"]
        by_kind = {}
        for k, v in a["by_kind"].items():
            by_kind[k] = {"cases": v["cases"], "passed": v["passed"],
                          "pass_rate": round(v["passed"] / v["cases"], 4) if v["cases"] else 0.0,
                          "score": round(v["score_sum"] / v["cases"], 4) if v["cases"] else 0.0}
        cost = None
        if price_in is not None or price_out is not None:
            cost = round((a["prompt_tokens"] * float(price_in or 0)
                          + a["completion_tokens"] * float(price_out or 0)) / 1e6, 4)
            tot["est_cost"] += cost or 0.0
        suites_out[name] = {
            "label": SUITE_LABELS.get(name, name),
            "cases": n, "dataset_cases": len(cases_by_suite.get(name, [])),
            "passed": a["passed"],
            "pass_rate": round(a["passed"] / n, 4) if n else 0.0,
            "score": round(a["score_sum"] / n, 4) if n else 0.0,
            "errors": a["errors"], "unsupported": a["unsupported"],
            "truncated": a["truncated"], "requests": a["requests"],
            "prompt_tokens": a["prompt_tokens"],
            "completion_tokens": a["completion_tokens"],
            "reasoning_tokens": a["reasoning_tokens"],
            "total_tokens": a["total_tokens"],
            "avg_latency_s": round(a["latency_sum"] / n, 2) if n else 0.0,
            "steps": a["steps"], "tool_calls": a["tool_calls"],
            "tool_errors": a["tool_errors"],
            "avg_steps": round(a["steps"] / n, 2) if n else 0.0,
            "avg_tool_calls": round(a["tool_calls"] / n, 2) if n else 0.0,
            "est_cost": cost,
            "by_kind": by_kind,
        }
        suites_out[name].update(_cot_fields(
            a["reasoning_list"], a["completion_list"], a["reasoning_tokens"],
            a["completion_tokens"], n, a["truncated"]))
        # 逐题思考 token 样本（供看板合并多套件后算总体中位数；体量很小）
        suites_out[name]["reasoning_per_case"] = list(a["reasoning_list"])
        for k in ("cases", "passed", "errors", "unsupported", "truncated", "requests",
                  "prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens",
                  "steps", "tool_calls", "tool_errors"):
            tot[k] += a[k]
        tot["latency_sum"] += a["latency_sum"]
        tot["reasoning_list"].extend(a["reasoning_list"])
        tot["completion_list"].extend(a["completion_list"])
    tot["pass_rate"] = round(tot["passed"] / tot["cases"], 4) if tot["cases"] else 0.0
    tot["avg_latency_s"] = round(tot["latency_sum"] / tot["cases"], 2) if tot["cases"] else 0.0
    tot["avg_steps"] = round(tot["steps"] / tot["cases"], 2) if tot["cases"] else 0.0
    tot["est_cost"] = round(tot["est_cost"], 4) if (price_in is not None or price_out is not None) else None
    totals_out = {k: v for k, v in tot.items()
                  if k not in ("latency_sum", "reasoning_list", "completion_list")}
    totals_out.update(_cot_fields(
        tot["reasoning_list"], tot["completion_list"], tot["reasoning_tokens"],
        tot["completion_tokens"], tot["cases"], tot["truncated"]))
    return {
        "suites": suites_out,
        "totals": totals_out,
        "dataset_fingerprint": fp,
        "seed": seed, "limit": limit, "repeat": repeat,
        "temperature": temperature,
        "endpoint": {"name": ep.get("name"), "model": ep.get("model"),
                     "base_url": ep.get("base_url"), "provider": ep.get("provider")},
        "options": options or {},
        "duration_s": round(duration_s, 2),
    }


def run_eval(store, endpoint, suites=None, limit=None, repeat=1, seed=0, conc=4,
             log=print, options=None, client=None, timeout=600, dry=False,
             cancel=None, on_start=None, resume_id=None):
    """执行一次评测并落库，返回 run dict（含 summary）。

    endpoint : 端点 dict（来自 store.get_eval_endpoint），至少含 name/base_url/model；
               也接受字符串（按名字查库）。
    client   : 可注入（测试用假客户端）；None 时按 endpoint 构造 ChatClient。
    dry      : 只构建数据集并打印计划，不请求端点、不落库。
    cancel   : threading.Event（可选）。被 set 后不再提交新用例；在途请求跑完并照常打分落库，
               随后把 run 以 status="cancelled" 收尾（summary 保留已完成用例的统计与 tokens）。
    on_start : 回调 on_start(run_id)，run 行落库后立即调用（Web 端据此把运行中任务关联到 runID）。
    resume_id: 续跑已有运行（runID）。沿用该 run 落库的 suites/seed/limit/repeat/options/temperature，
               跳过已落库的 case_key，只补跑缺失用例；最后用「已有 + 新完成」全量用例重算 summary
               并把 run 收尾为 ok/cancelled。指纹不一致时拒绝续跑。
    """
    if isinstance(endpoint, str):
        ep = store.get_eval_endpoint(endpoint)
        if ep is None:
            raise ValueError("端点不存在: %s（先 eval-endpoint-add 或编辑 config/endpoints.json）" % endpoint)
    else:
        ep = dict(endpoint or {})
    resume_run = None
    if resume_id:
        resume_run = store.get_eval_run(resume_id)
        if resume_run is None:
            raise ValueError("评测运行不存在: %s" % resume_id)
        if not ep or "base_url" not in ep:
            old_ep = None
            try:
                old_ep = store.get_eval_endpoint(resume_run.get("endpoint") or "")
            except Exception:
                old_ep = None
            if old_ep:
                ep = dict(old_ep)
            else:
                ep = {"name": resume_run.get("endpoint") or "",
                      "model": resume_run.get("model") or ""}
        cfg = resume_run.get("config") or {}
        names = list(resume_run.get("suites") or [])
        if not names:
            names = suites_mod.resolve_suites(cfg.get("suites") or suites)
        names = [n for n in names if n in suites_mod.MODULES]
        if not names:
            raise ValueError("运行 %s 没有可续跑的套件" % resume_id)
        limit = cfg.get("limit")
        repeat = max(1, int(cfg.get("repeat") or 1))
        seed = int(cfg.get("seed") or 0)
        options = dict(cfg.get("options") or {})
        if cfg.get("temperature") is not None:
            temperature = float(cfg["temperature"])
        else:
            temperature = float(ep.get("temperature") if ep.get("temperature") is not None
                                else DEFAULT_TEMPERATURE)
        conc = max(1, int(conc or 1))
    else:
        names = suites_mod.resolve_suites(suites)
        limit = int(limit) if limit else None
        repeat = max(1, int(repeat or 1))
        conc = max(1, int(conc or 1))
        seed = int(seed or 0)
        temperature = float(ep.get("temperature") if ep.get("temperature") is not None
                            else DEFAULT_TEMPERATURE)
        options = dict(options or {})

    # 端点级请求扩展参数：endpoint.extra.req_params（如 {"reasoning_effort": "high"}）。
    # 原样并入每个请求 body（不覆盖 temperature/max_tokens 等显式参数），非空时写入 run config；
    # 续跑优先沿用该 run 已记录的 req_params，保证同一 run 口径一致。
    _ep_extra = ep.get("extra") if isinstance(ep.get("extra"), dict) else {}
    _rp = _ep_extra.get("req_params")
    req_extra = dict(_rp) if isinstance(_rp, dict) else {}
    if resume_run is not None:
        _old_rp = (resume_run.get("config") or {}).get("req_params")
        if isinstance(_old_rp, dict):
            req_extra = dict(_old_rp)

    cases_by_suite = build_plan(names, seed=seed, limit=limit, options=options)
    fp = dataset_fingerprint(cases_by_suite, seed, repeat)
    if resume_run is not None:
        old_fp = (resume_run.get("config") or {}).get("dataset_fingerprint")
        if old_fp and old_fp != fp:
            raise ValueError("数据集指纹不一致（旧=%s 新=%s），无法续跑该运行" % (old_fp, fp))
    plan = plan_summary(cases_by_suite)

    if dry:
        log("数据集计划（dry-run，不请求端点）: seed=%d limit=%s repeat=%d" % (seed, limit, repeat))
        for name in names:
            p = plan[name]
            log("  %-22s %3d 题  kinds=%s  样例=%s" % (
                name, p["cases"], p["kinds"], ", ".join(p["sample_keys"])))
        log("  数据集指纹: %s（同 seed/题目/参数 → 同指纹，可逐题配对对比）" % fp)
        return {"dry": True, "plan": plan, "suites": names, "seed": seed,
                "limit": limit, "repeat": repeat, "dataset_fingerprint": fp,
                "options": options, "req_params": req_extra}

    if client is None:
        client = client_from_endpoint(ep, timeout=timeout)

    def _cancelled():
        if cancel is None:
            return False
        try:
            return bool(cancel.is_set())
        except Exception:
            return False

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    if resume_run is not None:
        run_id = resume_id
        config = dict(resume_run.get("config") or {})
        config.update({"seed": seed, "limit": limit, "repeat": repeat, "conc": conc,
                       "temperature": temperature, "options": options,
                       "timeout_s": timeout, "dataset_fingerprint": fp})
        if req_extra:
            config["req_params"] = dict(req_extra)
        run_row = {"id": run_id,
                   "endpoint": resume_run.get("endpoint") or ep.get("name") or "",
                   "model": resume_run.get("model") or ep.get("model") or "",
                   "collected_at": resume_run.get("collected_at") or started,
                   "status": "running", "suites": names, "config": config,
                   "summary": resume_run.get("summary") or {}, "error": None,
                   "started_at": resume_run.get("started_at") or started, "finished_at": ""}
    else:
        run_id = gen_eval_id(store)
        config = {"seed": seed, "limit": limit, "repeat": repeat, "conc": conc,
                  "temperature": temperature, "options": options,
                  "timeout_s": timeout, "dataset_fingerprint": fp}
        if req_extra:
            config["req_params"] = dict(req_extra)
        run_row = {"id": run_id, "endpoint": ep.get("name") or "", "model": ep.get("model") or "",
                   "collected_at": started, "status": "running", "suites": names,
                   "config": config, "summary": {}, "error": None,
                   "started_at": started, "finished_at": ""}
    store.save_eval_run(run_row)
    if on_start is not None:
        try:
            on_start(run_id)
        except Exception:
            pass

    raw_dir = os.path.join(os.path.dirname(os.path.abspath(store.db_path)), "evals", run_id)
    os.makedirs(raw_dir, exist_ok=True)
    raw_paths = {name: os.path.join(raw_dir, name + ".jsonl") for name in names}
    raw_files = {name: open(raw_paths[name], "a" if resume_run is not None else "w",
                            encoding="utf-8", newline="\n")
                 for name in names}
    raw_lock = threading.Lock()
    accs = {name: _new_suite_acc() for name in names}
    suite_total = {name: 0 for name in names}
    for name in names:
        suite_total[name] = len(cases_by_suite[name]) * repeat
    suite_done = {name: 0 for name in names}
    planned_total = sum(suite_total.values())
    # 续跑：把已落库用例的统计装回累加器，后续只补跑未落库的 case_key
    done_keys = set()
    if resume_run is not None:
        for row in store.get_eval_cases(run_id):
            key = row.get("case_key")
            sname = row.get("suite") or ""
            if not key or key in done_keys or sname not in accs:
                continue
            done_keys.add(key)
            _acc_add(accs[sname], row.get("kind") or "", row.get("response") or {},
                     row.get("score") or {}, row.get("status") or "ok")
            suite_done[sname] += 1
    t_start = time.perf_counter()

    if resume_run is not None:
        log("评测续跑 %s：端点=%s 模型=%s 套件=%s 已完成=%d/%d 待补跑=%d 并发=%d seed=%d 指纹=%s" % (
            run_id, run_row["endpoint"], run_row["model"], ",".join(names),
            len(done_keys), planned_total, planned_total - len(done_keys), conc, seed, fp))
    else:
        log("评测启动 %s：端点=%s 模型=%s 套件=%s 题量=%d×%d 并发=%d seed=%d 指纹=%s%s" % (
            run_id, ep.get("name"), ep.get("model"), ",".join(names),
            sum(len(v) for v in cases_by_suite.values()), repeat, conc, seed, fp,
            (" 额外请求参数=%s" % json.dumps(req_extra, ensure_ascii=False)) if req_extra else ""))

    def do_one(suite, case, rep):
        output = execute_case(client, case, temperature, extra=req_extra)
        try:
            score = suites_mod.score(suite, case, output)
        except Exception as e:   # 打分器 bug 不应中断整轮
            score = {"pass": False, "score": 0.0,
                     "checks": [{"name": "scorer", "pass": False, "detail": repr(e)}],
                     "detail": "打分异常: %r" % (e,)}
        status = score.pop("status", None) or ("ok" if output.get("ok") else "error")
        key = case["case_key"] if repeat == 1 else "%s#r%d" % (case["case_key"], rep + 1)
        return suite, case, rep, key, output, score, status

    def save_case_row(row):
        """落库一条用例；运行记录若被外部删除（外键失败），重建 run 行后重试一次。"""
        try:
            store.save_eval_case(row)
            return
        except Exception as e:
            err = e
        if store.get_eval_run(run_id) is None:
            try:
                store.save_eval_run(dict(run_row))
                store.save_eval_case(row)
                if not healed["done"]:
                    healed["done"] = True
                    log("  [!] 运行记录 %s 曾被删除，已重新写入并继续逐用例落库" % run_id)
                return
            except Exception as e2:
                log("  [x] 落库失败 %s: %r（重建运行记录也失败: %r）" % (row["case_key"], err, e2))
                return
        log("  [x] 落库失败 %s: %r" % (row["case_key"], err))

    # 有界调度：同时在途（已提交未返回）的请求不超过 conc 个；中断后不再提交新用例，
    # 等已在途的请求返回并照常打分/落库，然后收尾。
    tasks = []
    for rep in range(repeat):
        for name in names:
            for case in cases_by_suite[name]:
                key = case["case_key"] if repeat == 1 else "%s#r%d" % (case["case_key"], rep + 1)
                if key not in done_keys:
                    tasks.append((name, case, rep))
    total_tasks = len(tasks)
    next_idx = 0
    done_count = len(done_keys)
    healed = {"done": False}
    inflight = {}
    pool = ThreadPoolExecutor(max_workers=conc)
    try:
        while next_idx < total_tasks or inflight:
            while next_idx < total_tasks and len(inflight) < conc and not _cancelled():
                name, case, rep = tasks[next_idx]
                next_idx += 1
                inflight[pool.submit(do_one, name, case, rep)] = True
            if not inflight:
                break
            done_futs, _ = futures_wait(list(inflight), timeout=0.5,
                                        return_when=FIRST_COMPLETED)
            for fut in done_futs:
                inflight.pop(fut, None)
                try:
                    suite, case, rep, key, output, score, status = fut.result()
                except Exception as e:
                    log("  [x] 任务异常: %r" % (e,))
                    continue
                done_count += 1
                kind = case.get("kind") or ""
                _acc_add(accs[suite], kind, output, score, status)
                suite_done[suite] += 1
                # ---- 轨迹 JSONL ----
                rec = {
                    "run_id": run_id, "case_key": key, "suite": suite, "kind": kind,
                    "status": status, "temperature": temperature,
                    "meta": case.get("meta") or {},
                    "check": case.get("check") or {},
                    "prompt": _case_prompt_snapshot(case),
                    "output": {
                        "ok": output.get("ok"), "error": output.get("error"),
                        "error_type": output.get("error_type"),
                        "status_code": output.get("status_code"),
                        "content": output.get("content"),
                        "reasoning": (output.get("reasoning") or "")[:RAW_KEEP_REASONING_CHARS],
                        "tool_calls": output.get("tool_calls"),
                        "finish_reason": output.get("finish_reason"),
                        "finish_reasons": output.get("finish_reasons"),
                        "usage": output.get("usage"), "latency_s": output.get("latency_s"),
                        "attempts": output.get("attempts"), "requests": output.get("requests"),
                        "turns": output.get("turns"),
                        "replies": [str(x)[:RAW_KEEP_REPLY_CHARS] for x in (output.get("replies") or [])],
                        "truncated": output.get("truncated"),
                        "steps": output.get("steps"),
                        "tool_calls_total": output.get("tool_calls_total"),
                        "tool_errors": output.get("tool_errors"),
                        "agent_result": output.get("agent_result"),
                        "trajectory": output.get("trajectory"),
                    },
                    "score": score,
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                with raw_lock:
                    raw_files[suite].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw_files[suite].flush()
                # ---- 落库 ----
                save_case_row({
                    "run_id": run_id, "case_key": key, "suite": suite, "kind": kind,
                    "status": status,
                    "payload": {"meta": case.get("meta") or {},
                                "check": case.get("check") or {},
                                "prompt_sha": prompt_digest(case),
                                "prompt_chars": _case_prompt_chars(case)},
                    "response": {
                        "ok": output.get("ok"), "error": output.get("error"),
                        "error_type": output.get("error_type"),
                        "status_code": output.get("status_code"),
                        "content": output.get("content"),
                        "reasoning": (output.get("reasoning") or "")[:RAW_KEEP_REASONING_CHARS],
                        "tool_calls": output.get("tool_calls"),
                        "finish_reason": output.get("finish_reason"),
                        "usage": output.get("usage"),
                        "latency_s": output.get("latency_s"),
                        "attempts": output.get("attempts"), "turns": output.get("turns"),
                        "replies": [str(x)[:RAW_KEEP_REPLY_CHARS] for x in (output.get("replies") or [])],
                        "truncated": output.get("truncated"),
                        "steps": output.get("steps"),
                        "tool_calls_total": output.get("tool_calls_total"),
                        "tool_errors": output.get("tool_errors"),
                        "agent_result": output.get("agent_result"),
                    },
                    "score": score, "raw_file": raw_paths[suite],
                    "duration_s": output.get("latency_s"),
                })
                if suite_done[suite] == suite_total[suite]:
                    a = accs[suite]
                    log("  ✓ %-22s %d/%d 通过（%.1f%%）  平均分 %.3f  tokens=%d+%d  %.1fs" % (
                        suite, a["passed"], a["cases"],
                        100.0 * a["passed"] / max(1, a["cases"]),
                        a["score_sum"] / max(1, a["cases"]),
                        a["prompt_tokens"], a["completion_tokens"], a["latency_sum"]))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for f in raw_files.values():
            try:
                f.close()
            except Exception:
                pass

    cancelled = _cancelled() and next_idx < total_tasks
    duration = time.perf_counter() - t_start
    if resume_run is not None:
        duration += float((resume_run.get("summary") or {}).get("duration_s") or 0.0)
    summary = _finalize_summary(accs, cases_by_suite, ep, seed, limit, repeat,
                                temperature, options, fp, duration)
    completed_total = sum(a["cases"] for a in accs.values())
    summary["cancelled"] = bool(cancelled)
    summary["planned_cases"] = planned_total
    summary["completed_cases"] = completed_total
    finished = time.strftime("%Y-%m-%d %H:%M:%S")
    if cancelled:
        err = "已中断：完成 %d/%d 题" % (completed_total, planned_total)
        run_row.update({"status": "cancelled", "summary": summary,
                        "finished_at": finished, "error": err})
        store.save_eval_run(run_row)
        log("评测已中断 %s：完成 %d/%d 题  通过率 %.1f%%（%d/%d）  总 tokens=%d  用时 %.1fs" % (
            run_id, completed_total, planned_total,
            100.0 * summary["totals"]["pass_rate"], summary["totals"]["passed"],
            summary["totals"]["cases"], summary["totals"]["total_tokens"], duration))
    else:
        run_row.update({"status": "ok", "summary": summary, "finished_at": finished})
        store.save_eval_run(run_row)
        if _cancelled():
            log("  （中断请求到达时全部用例已完成，按完整运行记录）")
        log("评测完成 %s：总通过率 %.1f%%（%d/%d）  总 tokens=%d  用时 %.1fs" % (
            run_id, 100.0 * summary["totals"]["pass_rate"], summary["totals"]["passed"],
            summary["totals"]["cases"], summary["totals"]["total_tokens"], duration))
    return store.get_eval_run(run_id)
