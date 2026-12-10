# -*- coding: utf-8 -*-
"""vLLM 在线压测客户端（单文件，跑在目标服务器本机，需 aiohttp）。

对 http://127.0.0.1:<port> 的 OpenAI 兼容 /v1/completions 发起闭式并发
（semaphore 控制同时在途数）流式请求，逐请求记录 TTFT/ITL/E2E/token 数，
同时采样 nvidia-smi，并抓取 /metrics 前后快照差分计算前缀缓存命中率。

场景语义（长上下文 + 前缀缓存，对齐官方 prefix_repetition 形态）：
  全部请求共享长前缀（如 128k，预热 1 发建立），每请求仅带少量新增后缀；
  文本由句式模板 + 主题词表组成的有意义文档生成（替代随机词表循环拼接），
  后缀开头嵌入请求序号保证逐请求唯一；token 数经 tokenize/探针双路探测
  迭代矫正（summary.token_calibration 记录目标/实测/迭代数，轨迹 usage 可复核）；
  逐请求记录：
    - TTFT / ITL / E2E / usage token 数
    - prefill 速度 = (prompt_tokens − 前缀缓存命中 token) / ttft
      （只算新增部分，含排队；命中量优先取 /metrics 差分 hits 均摊到每请求，
        计数器缺失时按配置 prefix_tokens 退化，见 main_async）
    - decode 速度  = completion_tokens / (e2e - ttft)（单流解码速度）
  汇总输出 avg/p50/p90/p95/p99 与吞吐；速度类的 p95 按本项目统一口径 = 95% 请求 ≥ 该速度
  （取值即标准升序 p5，慢而不极端；延迟类 p95 维持行业口径：95% 请求 ≤ 该值）。

输出:
  --jsonl PATH   每请求一行 JSON（轨迹）
  stdout 最后一行: BENCH_JSON:<summary json>
"""
import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time

# —— 有意义文本语料：推理/训练运维主题词表 + 句式模板（替代随机词表循环拼接）——
NOUNS = ("cluster node scheduler engine batch queue request token cache kernel tensor "
         "pipeline replica shard gateway endpoint workload throughput latency quota "
         "checkpoint metric alert dashboard incident rollback release config pool worker "
         "stream context layer weight gradient dataset partition broker ledger session").split()
VERBS = ("handles processes schedules allocates decodes streams replicates balances "
         "monitors retries validates throttles preempts evicts compacts reports routes "
         "truncates warms drains absorbs rebalances").split()
ADJS = ("steady bursty dense sparse warm cold idle busy heavy light stable transient "
        "long short gradual sudden smooth noisy").split()
TEMPLATES = (
    "The {adj} {noun} {verb} {d} {noun2} in the {adj2} window.",
    "During the {adj} phase, the {noun} {verb} up to {d} {noun2} per second.",
    "Engineers reviewed the {noun} after the {adj} {noun2} exceeded {d} percent.",
    "A {adj} {noun} can {verb2} {d} {noun2} without dropping any request.",
    "When the {noun} stays {adj}, the {noun2} tends to {verb2} within {d} milliseconds.",
    "The team {verb} the {adj} {noun} and {verb2} the {noun2} every {d} hours.",
    "Metrics show the {adj} {noun2} {verb} near {d} units during peak hours.",
    "After the {noun} turned {adj}, the {noun2} {verb} {d} additional {noun3}.",
    "Operators tuned the {noun} so the {adj} {noun2} {verb2} smoothly at {d} parallel streams.",
    "The {adj} {noun} and the {noun2} {verb} together, keeping {d} {noun3} in flight.",
)

METRIC_LINE_RE = re.compile(r"^(vllm:[^\s{}]+)(\{[^}]*\})?\s+([0-9.eE+NaNn-]+)\s*$")


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(q / 100.0 * (len(s) - 1))))
    return round(s[idx], 3)


def stats(vals):
    if not vals:
        return {"avg": None, "p5": None, "p50": None, "p90": None, "p95": None, "p99": None}
    return {"avg": round(sum(vals) / len(vals), 3), "p5": pct(vals, 5),
            "p50": pct(vals, 50), "p90": pct(vals, 90), "p95": pct(vals, 95),
            "p99": pct(vals, 99)}


def _sentence(rng):
    """按句式模板填充主题词表/数字，生成一条语法完整、有信息量的句子。"""
    t = rng.choice(TEMPLATES)
    slots = {}
    for key in set(re.findall(r"\{(\w+)\}", t)):
        base = key.rstrip("0123456789")
        if base == "d":
            slots[key] = str(rng.randint(2, 9973))
        elif base == "adj":
            slots[key] = rng.choice(ADJS)
        elif base == "verb":
            slots[key] = rng.choice(VERBS)
        else:
            slots[key] = rng.choice(NOUNS)
    return t.format(**slots)


def gen_text(rng, n_words):
    """有意义文本：模板句 + 小节标题组成的文档，词数精确 = n_words（词边界裁剪）。"""
    n_words = max(1, int(n_words))
    chunks = []
    total = 0
    while total < n_words:
        if chunks and rng.random() < 0.06:
            s = ("Section %d: %s %s and %s status."
                 % (rng.randint(1, 99), rng.choice(NOUNS).title(),
                    rng.choice(ADJS), rng.choice(NOUNS)))
        else:
            s = _sentence(rng)
        chunks.append(s)
        total += len(s.split())
    return " ".join(" ".join(chunks).split()[:n_words])


def gen_suffix(rng, seq, n_words):
    """逐请求唯一后缀：开头嵌入 seq（保证块级缓存不互撞、轨迹可对齐），
    正文为模板文档，总词数 = n_words。"""
    tag = "warmup" if seq is None or seq < 0 else "request %05d" % seq
    lead = "Scenario %s with %s %s profile." % (tag, rng.choice(ADJS), rng.choice(NOUNS))
    body = gen_text(rng, max(1, int(n_words)))
    return " ".join((lead + " " + body).split()[:max(1, int(n_words))])


def parse_metrics(text):
    """Prometheus 文本 -> {metric_name: value}（取无 label 的原始行，label 行求和）。"""
    out = {}
    for line in (text or "").splitlines():
        m = METRIC_LINE_RE.match(line.strip())
        if not m:
            continue
        name, _, val = m.group(1), m.group(2) or "", m.group(3)
        try:
            v = float(val)
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + v
    return out


def cache_hit_from_snapshots(before, after):
    """/metrics 差分 -> 前缀缓存命中率（自适应版本命名：抓所有 prefix_cache 计数器）。

    排除 *_created（时间戳 gauge），保留 0 增量以便区分"无缓存命中"与"计数器缺失"。
    """
    deltas = {}
    for name, after_v in after.items():
        if "prefix_cache" not in name or name.endswith("_created"):
            continue
        b = before.get(name, 0.0)
        d = after_v - b
        if d >= 0:
            deltas[name] = d
    hits = next((v for k, v in deltas.items() if "hit" in k), None)
    queries = next((v for k, v in deltas.items() if "quer" in k), None)
    rate = round(hits / queries, 4) if (hits is not None and queries) else None
    return rate, deltas


class Sampler(object):
    """nvidia-smi 1Hz 采样（线程池里跑子进程，不阻塞事件循环）。"""

    def __init__(self, interval=2.0):
        self.interval = interval
        self.samples = []
        self._stop = False
        self._task = None

    async def _loop(self):
        while not self._stop:
            t0 = time.perf_counter()
            try:
                loop = asyncio.get_running_loop()
                out = await loop.run_in_executor(
                    None, lambda: subprocess.run(
                        # BENCH_NVIDIA_SMI：docker 内 nvidia-smi 不在 PATH 时可覆盖
                        [os.environ.get("BENCH_NVIDIA_SMI", "nvidia-smi"),
                         "--query-gpu=index,utilization.gpu,memory.used,"
                         "power.draw,temperature.gpu,clocks.sm",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=10).stdout)
                for line in (out or "").splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 6:
                        try:
                            self.samples.append({
                                "t": round(time.perf_counter() - T0, 3),
                                "gpu": int(parts[0]), "util": float(parts[1]),
                                "mem_mib": float(parts[2]), "power_w": float(parts[3]),
                                "temp_c": float(parts[4]), "sm_clk": float(parts[5])})
                        except ValueError:
                            continue
            except Exception:
                pass
            wait = self.interval - (time.perf_counter() - t0)
            if wait > 0:
                await asyncio.sleep(wait)

    def start(self):
        self._task = asyncio.get_running_loop().create_task(self._loop())

    async def stop(self):
        self._stop = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass


T0 = time.perf_counter()


async def fetch_text(session, url, timeout):
    try:
        async with session.get(url, timeout=timeout) as r:
            return await r.text()
    except Exception:
        return ""


async def one_request(session, sem, url, model, body, timeout, use_stream_options,
                      out, seq, prompt_builder):
    """单个流式请求：记录 TTFT/ITL/E2E 与 usage；异常记为失败请求。

    prompt_builder(seq) 在拿到并发名额后才生成 prompt（共享前缀文本很大，
    避免一次性构造 num 份完整文本；seq 嵌入后缀保证逐请求唯一）；
    计时从实际发出（sem 排队后）起算。
    """
    rec = {"seq": seq, "offset_ms": None, "ttft_ms": None, "itls_ms": [],
           "e2e_ms": None, "prompt_tokens": None, "completion_tokens": None,
           "prefill_tps": None, "decode_tps": None, "ok": False, "error": None}
    t0 = None
    try:
        async with sem:
            payload = dict(body, prompt=prompt_builder(seq))
            if use_stream_options:
                payload["stream_options"] = {"include_usage": True}
            t0 = time.perf_counter()
            rec["offset_ms"] = round((t0 - T0) * 1000, 1)
            async with session.post(url, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    txt = (await resp.text())[:300]
                    raise RuntimeError("HTTP %d: %s" % (resp.status, txt))
                last = t0
                usage = None
                async for line in resp.content:
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    now = time.perf_counter()
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices and rec["ttft_ms"] is None:
                        rec["ttft_ms"] = round((now - t0) * 1000, 2)
                    elif rec["ttft_ms"] is not None:
                        rec["itls_ms"].append(round((now - last) * 1000, 2))
                    last = now
                rec["e2e_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if usage:
            rec["prompt_tokens"] = usage.get("prompt_tokens")
            rec["completion_tokens"] = usage.get("completion_tokens")
        # 单请求速度口径：decode = 输出 / decode 时长。
        # prefill 速度在汇总阶段统一计算——要剔除前缀缓存命中 token（共享前缀
        # 命中部分不算 prefill 工作量），依赖 /metrics 差分，见 main_async。
        if rec["ttft_ms"] is not None:
            n_out = rec["completion_tokens"] or (len(rec["itls_ms"]) + 1)
            if n_out and rec["e2e_ms"] and rec["e2e_ms"] > rec["ttft_ms"]:
                rec["decode_tps"] = round(
                    n_out / ((rec["e2e_ms"] - rec["ttft_ms"]) / 1000.0), 1)
        if rec["ttft_ms"] is not None:
            rec["ok"] = True
    except Exception as e:
        rec["error"] = repr(e)[:200]
        if t0 is not None:
            rec["e2e_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    out.append(rec)


async def warmup_request(session, url, model, prompt, timeout):
    """预热请求（共享前缀场景先建立前缀缓存，不计入统计）。"""
    body = {"model": model, "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "stream": False}
    try:
        async with session.post(url, json=body, timeout=timeout) as r:
            await r.read()
            return r.status == 200
    except Exception:
        return False


async def main_async(opt):
    import aiohttp
    base = "http://%s:%d" % (opt.host, opt.port)
    url = base + "/v1/completions"
    timeout = aiohttp.ClientTimeout(total=opt.timeout)
    conn = aiohttp.TCPConnector(limit=max(opt.conc * 2, 32))
    summary = {"label": opt.label, "host": opt.host, "port": opt.port,
               "conc": opt.conc, "num": opt.num, "in_tokens": opt.in_tokens,
               "out_tokens": opt.out_tokens, "prefix_tokens": opt.prefix_tokens,
               "unique_tokens": max(0, opt.in_tokens - opt.prefix_tokens),
               "timeout_s": opt.timeout, "completed": 0, "failed": 0,
               "errors": [], "token_count_method": "approx-chars/4",
               "cache_hit_rate": None, "gpu_samples": []}
    rng = random.Random(opt.seed)
    cal_rng = random.Random(opt.seed + 1)   # 校准专用 rng，不扰动压测文本序列

    async with aiohttp.ClientSession(connector=conn) as session:
        # 模型名
        model = opt.model
        if not model:
            txt = await fetch_text(session, base + "/v1/models", timeout)
            try:
                model = (json.loads(txt).get("data") or [{}])[0].get("id")
            except Exception:
                model = None
        summary["model"] = model
        if not model:
            summary["errors"].append("无法获取模型名（/v1/models 失败），用 --model 指定")
            print("BENCH_JSON:" + json.dumps(summary))
            return

        # token 校准：优先 /v1/tokenize
        words_per_tok = 0.75   # 经验默认：1 token ≈ 1.33 words -> 1 word ≈ 0.75 token
        probe_text = gen_text(rng, 256)
        txt = ""
        try:
            async with session.post(base + "/v1/tokenize",
                                    json={"model": model, "prompt": probe_text},
                                    timeout=aiohttp.ClientTimeout(total=15)) as r:
                if r.status == 200:
                    txt = await r.text()
        except Exception:
            pass
        if txt:
            try:
                ids = json.loads(txt).get("tokens") or []
                if ids:
                    words_per_tok = len(ids) / 256.0
                    summary["token_count_method"] = "tokenize-calibrated"
            except Exception:
                pass
        if summary["token_count_method"] == "approx-chars/4":
            # /v1/tokenize 不可用（如 404）-> max_tokens=1 探针读 usage.prompt_tokens
            try:
                async with session.post(url, json={"model": model, "prompt": probe_text,
                                                   "max_tokens": 1, "temperature": 0},
                                         timeout=aiohttp.ClientTimeout(total=30)) as r:
                    if r.status == 200:
                        d = json.loads(await r.text())
                        pt = (d.get("usage") or {}).get("prompt_tokens") or 0
                        if pt > 0:
                            words_per_tok = pt / 256.0
                            summary["token_count_method"] = "completions-probe-calibrated"
            except Exception:
                pass
        summary["words_per_token"] = round(words_per_tok, 4)

        # 构造请求体（prefix 共享 / suffix 唯一）+ token 矫正：
        # 先按探测比例估词数，再对"真实生成文本"测 token 迭代逼近目标
        # （/v1/tokenize 优先，completions max_tokens=1 探针兜底；结果记入
        #   summary.token_calibration，轨迹 usage.prompt_tokens 可复核）。
        cal = {"method": summary["token_count_method"], "iterations": 0}
        uniq_target = max(1, opt.in_tokens - opt.prefix_tokens)
        prefix_target = max(0, opt.prefix_tokens)

        async def count_tokens(text):
            try:
                async with session.post(base + "/v1/tokenize",
                                        json={"model": model, "prompt": text},
                                        timeout=aiohttp.ClientTimeout(total=60)) as r:
                    if r.status == 200:
                        ids = json.loads(await r.text()).get("tokens") or []
                        if ids:
                            cal["method"] = "tokenize"
                            return len(ids)
            except Exception:
                pass
            try:
                async with session.post(url, json={"model": model, "prompt": text,
                                                   "max_tokens": 1, "temperature": 0},
                                        timeout=aiohttp.ClientTimeout(total=180)) as r:
                    if r.status == 200:
                        pt = ((json.loads(await r.text()).get("usage")
                               or {}).get("prompt_tokens") or 0)
                        if pt > 0:
                            cal["method"] = "completions-probe"
                            return pt
            except Exception:
                pass
            return None

        async def calibrate_words(target_tokens, start_words, build):
            """迭代矫正词数：生成 -> 测真实 token -> 按比例修正，最多 4 轮，
            容差 max(8, 0.5%)。返回 (words, measured_tokens 或 None)。"""
            words = max(1, int(start_words))
            measured = None
            for it in range(4):
                t = await count_tokens(build(words))
                if t is None:
                    return words, None            # 两路探测都失败 -> 保留估算词数
                measured = t
                cal["iterations"] = it + 1
                if abs(t - target_tokens) <= max(8, int(target_tokens * 0.005)):
                    break
                words = max(1, int(words * target_tokens / float(t)))
            return words, measured

        prefix_words = int(prefix_target / words_per_tok) if prefix_target else 0
        if prefix_target:
            prefix_words, p_act = await calibrate_words(
                prefix_target, prefix_words, lambda w: gen_text(cal_rng, w))
        else:
            p_act = None
        suffix_words = max(1, int(uniq_target / words_per_tok))
        s_acts = []
        for seq in range(3):   # 后缀抽样 3 条矫正（逐请求文本有 ±小抖动，取抽样口径）
            suffix_words, s_act = await calibrate_words(
                uniq_target, suffix_words, lambda w, q=seq: gen_suffix(cal_rng, q, w))
            if s_act is not None:
                s_acts.append(s_act)
        prefix_text = gen_text(rng, prefix_words) if prefix_words else ""
        summary["token_calibration"] = {
            "method": cal["method"] if (p_act is not None or s_acts) else "estimate-only",
            "iterations": cal["iterations"],
            "tolerance": "max(8, 0.5%)",
            "prefix_target_tokens": prefix_target, "prefix_actual_tokens": p_act,
            "prefix_words": prefix_words,
            "suffix_target_tokens": uniq_target,
            "suffix_actual_tokens": s_acts or None,
            "suffix_words": suffix_words}
        body = {"model": model, "max_tokens": opt.out_tokens, "temperature": 0.7,
                "ignore_eos": True, "stream": True}

        # 预热（共享前缀场景建立前缀缓存）
        if opt.warmup > 0:
            ok = await warmup_request(session, url, model,
                                      prefix_text + " " + gen_suffix(rng, -1, suffix_words),
                                      aiohttp.ClientTimeout(total=opt.timeout))
            summary["warmup_ok"] = ok

        # /metrics 前快照
        snap_before = parse_metrics(await fetch_text(session, base + "/metrics", timeout))

        # 压测
        sampler = Sampler(opt.sampler_interval)
        sampler.start()
        sem = asyncio.Semaphore(opt.conc)
        results = []
        t_start = time.perf_counter()

        # prompt 在拿到并发名额后才生成（共享前缀很大，避免一次构造 num 份全文）；
        # seq 嵌入后缀开头 -> 逐请求唯一（块级缓存不互撞）且轨迹可对齐
        def prompt_builder(seq):
            return (prefix_text + " " + gen_suffix(rng, seq, suffix_words)).strip()

        tasks = []
        for i in range(opt.num):
            tasks.append(asyncio.get_running_loop().create_task(
                one_request(session, sem, url, model, body, timeout,
                            opt.stream_options, results, i, prompt_builder)))
        await asyncio.gather(*tasks, return_exceptions=True)
        duration = time.perf_counter() - t_start
        await sampler.stop()
        summary["gpu_samples"] = sampler.samples

        # /metrics 后快照 -> 命中率
        snap_after = parse_metrics(await fetch_text(session, base + "/metrics", timeout))
        rate, deltas = cache_hit_from_snapshots(snap_before, snap_after)
        summary["cache_hit_rate"] = rate
        summary["prefix_cache_counters"] = deltas

        # 汇总
        for i, rec in enumerate(results):
            rec["seq"] = i
        ok = [r for r in results if r["ok"]]
        summary["completed"] = len(ok)
        summary["failed"] = len(results) - len(ok)
        summary["errors"] = [r["error"] for r in results if r["error"]][:5]
        ttfts = [r["ttft_ms"] for r in ok]
        itls = [x for r in ok for x in r["itls_ms"]]
        tpots = [round((r["e2e_ms"] - r["ttft_ms"]) / max(1, (r["completion_tokens"] or 1) - 1), 3)
                 for r in ok if r["completion_tokens"]]
        e2es = [r["e2e_ms"] for r in ok]
        out_toks = [r["completion_tokens"] or opt.out_tokens for r in ok]
        in_toks = [r["prompt_tokens"] for r in ok if r["prompt_tokens"]]
        # prefill 速度口径：剔除前缀缓存命中 token（共享前缀命中部分不计入
        # prefill 工作量）。优先用 /metrics 差分的 prefix_cache hits（token 计数）
        # 均摊到每请求；计数器缺失时退化为配置 prefix_tokens（假设前缀全命中）。
        hits_tok = next((v for k, v in deltas.items() if "hit" in k), None)
        cached_per_req = (hits_tok / len(ok)) if (hits_tok is not None and ok) else None
        for r in ok:
            cached = cached_per_req if cached_per_req is not None else opt.prefix_tokens
            base = r["prompt_tokens"] or opt.in_tokens
            if r["ttft_ms"] is not None and base:
                r["prefill_tps"] = round(
                    max(1, base - cached) / (r["ttft_ms"] / 1000.0), 1)
        summary["prefill_basis"] = ("metrics-hits-per-req"
                                    if cached_per_req is not None else "prefix_tokens")
        prefill_tps = [r["prefill_tps"] for r in ok if r.get("prefill_tps")]
        decode_tps = [r["decode_tps"] for r in ok if r.get("decode_tps")]
        summary["duration_s"] = round(duration, 3)
        summary["req_throughput"] = round(len(ok) / duration, 3) if duration else None
        summary["output_tok_per_s"] = round(sum(out_toks) / duration, 1) if duration else None
        summary["total_tokens"] = {"input_avg": round(sum(in_toks) / len(in_toks), 1) if in_toks else None,
                                   "output_avg": round(sum(out_toks) / len(out_toks), 1) if out_toks else None}
        summary["ttft_ms"] = stats(ttfts)
        summary["itl_ms"] = stats(itls)
        summary["tpot_ms"] = stats(tpots)
        summary["e2e_ms"] = stats(e2es)
        summary["prefill_tps"] = stats(prefill_tps)
        summary["decode_tps"] = stats(decode_tps)
        # 口径统一（项目约定）：速度类 "p95" = 95% 请求 ≥ 该速度（慢而不极端），
        # 取值即标准升序 p5；延迟类（TTFT/ITL/TPOT/E2E）的 p95 维持行业升序口径
        # （95% 请求 ≤ 该值）。标准升序 p95（最快 5% 门槛）如需复查，用 JSONL 重算。
        for _name in ("prefill_tps", "decode_tps"):
            _st = summary[_name]
            _st["p95"] = _st.get("p5")
            _st.pop("p5", None)

    # 轨迹落盘
    if opt.jsonl:
        with open(opt.jsonl, "w", encoding="utf-8") as f:
            for rec in sorted(results, key=lambda r: r["seq"] or 0):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("BENCH_JSON:" + json.dumps(summary))


def main():
    global T0
    T0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="infer-sota vLLM bench client")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--num", type=int, default=32)
    ap.add_argument("--in-tokens", type=int, default=1024, dest="in_tokens")
    ap.add_argument("--out-tokens", type=int, default=128, dest="out_tokens")
    ap.add_argument("--prefix-tokens", type=int, default=0, dest="prefix_tokens")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--sampler-interval", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label", default="")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--no-stream-options", dest="stream_options",
                    action="store_false", help="不使用 stream_options.include_usage")
    opt = ap.parse_args()
    try:
        asyncio.run(main_async(opt))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
